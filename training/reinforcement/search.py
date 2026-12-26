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

from collections import deque
from dataclasses import dataclass, field
import math
import time
from typing import Any, Sequence

import numpy as np
import torch

from ..models import hand_select as HS
from ..models.tactical import PLAY_HAND_ACTION_NAMES
from ..sim.env import ACTION_INDEX, ACTIONS, BalatroEnv, BalatroVecEnv, DECKS, IDS
from .combat_weights import CombatWeightsEstimator, compute_combat_weights_batch, predict_pwin_tensor
from .mcts import (
    MacroCandidate,
    _validate_and_pack_symbolic,
    build_macro_candidates_batch,
    decode_greedy_picks_batch,
    has_utility_reorder_opp,
    improved_policy_from_q,
    sequential_halving_stages,
    sigma_transform,
    smooth_log_prior,
)

_REORDER_ID = ACTION_INDEX["REORDER_JOKERS"]
_REROLL_BOSS_ID = ACTION_INDEX["REROLL_BOSS"]
_SKIP_BLIND_ID = ACTION_INDEX["SKIP_BLIND"]
_SELECT_BLIND_ID = ACTION_INDEX["SELECT_BLIND"]
_END_SHOP_ID = ACTION_INDEX["END_SHOP"]
_REROLL_ID = ACTION_INDEX["REROLL"]
_SKIP_PACK_ID = ACTION_INDEX["SKIP_PACK"]
_CASH_OUT_ID = ACTION_INDEX["CASH_OUT"]
_ROLL_MAX = 80
_GAME_MAX = 800
_EG_ALPHA = 0.05

# Actions in Shop / Pack / BlindSelect that reveal unseen RNG and MUST be averaged over re-randomized worlds.
_STOCHASTIC_SHOP_ACTIONS: frozenset[int] = frozenset(
    {
        _REROLL_ID,
        _REROLL_BOSS_ID,
        _SKIP_BLIND_ID,
        _SELECT_BLIND_ID,
        *(ACTION_INDEX[f"OPEN_{i}"] for i in range(4)),
        *(ACTION_INDEX[f"PICK_{i}"] for i in range(8)),
        *(ACTION_INDEX[f"BUY_USE_{i}"] for i in range(8)),
        *(ACTION_INDEX[f"USE_CONS_{i}"] for i in range(10)),
    }
)
_SELL_JOKER_IDS: tuple[int, ...] = tuple(ACTION_INDEX[f"SELL_JOKER_{i}"] for i in range(20))
_BUY_IDS: tuple[int, ...] = tuple(ACTION_INDEX[f"BUY_{i}"] for i in range(8))
_PLAY_ID: int = ACTION_INDEX["PLAY"]
_PLAY_HAND_IDS: tuple[int, ...] = tuple(ACTION_INDEX[n] for n in PLAY_HAND_ACTION_NAMES)
_PLAY_ANY_IDS: frozenset[int] = frozenset(_PLAY_HAND_IDS)
_PLAY_AID_TO_HT: dict[int, int] = {aid: ht for ht, aid in enumerate(_PLAY_HAND_IDS)}
_DNA_CID: int = int(IDS["center"]["j_dna"]) + 1
_SIXTH_CID: int = int(IDS["center"]["j_sixth_sense"]) + 1
_SQUARE_CID: int = int(IDS["center"]["j_square"]) + 1
_STONE_CID: int = int(IDS["center"]["m_stone"]) + 1
_STRONG_SKIP_TAG_IDS: frozenset[int] = frozenset(
    int(IDS["tag"][k]) + 1
    for k in (
        "tag_investment",
        "tag_voucher",
        "tag_negative",
        "tag_coupon",
        "tag_double",
    )
    if k in IDS.get("tag", {})
)
_BOSS_DELAYED_TAG_IDS: frozenset[int] = frozenset(
    int(IDS["tag"][k]) + 1
    for k in ("tag_investment", "tag_double")
    if k in IDS.get("tag", {})
)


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
                cd = json.loads(cj.read_text(encoding="utf-8"))
                if cd.get("pwin_mode", False) or cd.get("critic_type") == "hl_gauss_pwin":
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
                if blob.get("cfg", {}).get("pwin_mode", False) or blob.get("cfg", {}).get("critic_type") == "hl_gauss_pwin":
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


def _det_uniform(world_seed: int, step_idx: int) -> float:
    """Deterministic `[0, 1)` pseudo-random draw keyed by `(world_seed, step_idx)` for shared interior CRN."""
    z = (int(world_seed) + 0x9E37_79B9_7F4A_7C15 + int(step_idx) * 0xBF58_476D_1CE4_E5B9) & 0xFFFF_FFFF_FFFF_FFFF
    z = ((z ^ (z >> 30)) * 0xBF58_476D_1CE4_E5B9) & 0xFFFF_FFFF_FFFF_FFFF
    z = ((z ^ (z >> 27)) * 0x94D0_49BB_1331_11EB) & 0xFFFF_FFFF_FFFF_FFFF
    z = z ^ (z >> 31)
    return float((z & 0x001F_FFFF_FFFF_FFFF) / float(1 << 53))


def _blind_progress(obs_row: np.ndarray, sc_off: int | None) -> tuple[int, int, int, int]:
    """Returns `(st_idx, blind_progress = round + skips, on_deck, round_num)` from flat obs row."""
    if sc_off is None or sc_off < 0:
        return 3, 0, 1, 0
    st_idx = int(np.argmax(obs_row[sc_off : sc_off + 10]))
    rnd = int(round(float(obs_row[sc_off + 11])))
    on_deck = int(round(float(obs_row[sc_off + 26])))
    skips = int(round(float(obs_row[sc_off + 33])))
    return st_idx, rnd + skips, on_deck, rnd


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
    if critic_is_pwin or getattr(model, "critic_type", "") == "hl_gauss_pwin":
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
    seed_folds: torch.Tensor | None = None,
    critic_fold_models: Sequence[Any] | None = None,
    lcb_beta: float = 0.0,
) -> torch.Tensor:
    """Batched GPU evaluation of `P(win)` on non-terminal leaf states."""
    return predict_pwin_tensor(
        model,
        obs_t,
        amp=amp,
        value_source=value_source,
        critic_is_pwin=critic_is_pwin,
        seed_folds=seed_folds,
        critic_fold_models=critic_fold_models,
        lcb_beta=lcb_beta,
    )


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
    solver_controlled: bool = False
    is_full_search: bool = True
    cand_actions: np.ndarray | None = None
    cand_qs: np.ndarray | None = None
    cand_priors: np.ndarray | None = None
    cand_valid: np.ndarray | None = None


@dataclass(slots=True)
class _MacroVineJob:
    """Tracks one parked game's asynchronous Stage 1 -> Stage 2 CRN macro rollouts."""

    job_id: int
    slot_key: int
    env: BalatroEnv
    game_id: int
    decision_id: int
    tgt_ante: int
    cands: list[MacroCandidate]
    greedy_ci: int
    ga: int
    greedy_pks: list[int]
    mask_row: np.ndarray
    probs_row: np.ndarray
    lp_row: np.ndarray
    pwin_val: float
    q_worlds: list[dict[int, float]]
    stage: int = 1
    pending_tasks: int = 0
    cand_seqs: list[list[tuple[int, tuple[int, ...]]]] | None = None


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
    prog_0: int = 0
    target_prog: int = 0
    forbid_first_skip: bool = False
    root_in_shop: bool = False
    shop_steps: int = 0
    game_id: int = 0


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
        shop_beam: bool = False,
        shop_beam_width: int = 6,
        shop_beam_depth: int = 2,
        shop_beam_worlds: int = 4,
        shop_beam_round_gate: bool = True,
        shop_beam_verify_finalists: int = 0,
        shop_beam_verify_worlds: int = 6,
        shop_beam_verify_blinds: int = 1,
        lethal_verb_guard: bool = True,
        gumbel_m: int = 10,
        round_sim_budget: int = 48,
        shop_sim_budget: int = 64,
        shop_horizon_blinds: int = 1,
        shop_kl_tau: float = 0.08,
        shop_kl_top_k: int = 3,
        shop_kl_depth: int = 2,
        shop_conf_thresh: float = 0.88,
        max_shop_interior_steps: int = 12,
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
        critic_fold_models: Sequence[Any] | None = None,
        critic_lcb_beta: float = 0.0,
        lp_prior_mix: float = 0.005,
        q_span_floor: float = 0.0,
        combat_solver: bool = False,
        rollout_combat_solver: bool = False,
        full_combat: bool = False,
        combat_weights: bool = False,
        combat_model: Any | None = None,
        playout_cap_p: float = 1.0,
        macro_explore_prob: float = 0.0,
        macro_vine_search: bool = False,
        macro_search_max_ante: int = 5,
        macro_search_full_ante: int = 0,
        macro_search_arms: int = 4,
        macro_search_stage1_worlds: int = 8,
        macro_search_worlds: int = 24,
        macro_search_horizon_antes: int = 1,
        macro_search_ent_thresh: float = 1.05,
        macro_search_min_margin: float = 0.06,
        macro_search_se_mult: float = 1.5,
        macro_search_max_per_game: int = 4,
        macro_search_shop_dollars: float = 0.0,
        macro_shop_seq: bool = False,
        macro_seq_depth: int = 3,
        macro_early_blind_ante: int = 0,
        proposer_model: Any | None = None,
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
        self.shop_beam = bool(shop_beam)
        self.shop_beam_width = max(2, int(shop_beam_width))
        self.shop_beam_depth = max(1, min(3, int(shop_beam_depth)))
        self.shop_beam_worlds = max(1, int(shop_beam_worlds))
        self.shop_beam_round_gate = bool(shop_beam_round_gate)
        self.shop_beam_verify_finalists = max(0, int(shop_beam_verify_finalists))
        self.shop_beam_verify_worlds = max(1, int(shop_beam_verify_worlds))
        self.shop_beam_verify_blinds = max(1, int(shop_beam_verify_blinds))
        self.lethal_verb_guard = bool(lethal_verb_guard)
        self.gumbel_m = max(2, int(gumbel_m))
        self.round_sim_budget = max(4, int(round_sim_budget))
        self.shop_sim_budget = max(4, int(shop_sim_budget))
        self.shop_horizon_blinds = max(1, int(shop_horizon_blinds))
        self.shop_kl_tau = max(0.0, float(shop_kl_tau))
        self.shop_kl_top_k = max(2, int(shop_kl_top_k))
        self.shop_kl_depth = max(0, int(shop_kl_depth))
        self.shop_conf_thresh = float(shop_conf_thresh)
        self.max_shop_interior_steps = max(2, int(max_shop_interior_steps))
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
        self.critic_fold_models = list(critic_fold_models) if critic_fold_models else None
        self.critic_lcb_beta = float(critic_lcb_beta)
        self.lp_prior_mix = float(lp_prior_mix)
        self.q_span_floor = float(q_span_floor)
        self.combat_solver = bool(combat_solver or full_combat)
        self.rollout_combat_solver = bool(rollout_combat_solver)
        self.full_combat = bool(full_combat)
        self.combat_weights = bool(combat_weights)
        self.combat_model = combat_model
        self.playout_cap_p = float(np.clip(playout_cap_p, 0.0, 1.0))
        self.macro_explore_prob = float(np.clip(macro_explore_prob, 0.0, 0.5))
        self.macro_vine_search = bool(macro_vine_search)
        self.macro_search_max_ante = max(1, int(macro_search_max_ante))
        self.macro_search_full_ante = max(0, int(macro_search_full_ante))
        self.macro_search_arms = max(2, int(macro_search_arms))
        self.macro_search_stage1_worlds = max(2, int(macro_search_stage1_worlds))
        self.macro_search_worlds = max(self.macro_search_stage1_worlds, int(macro_search_worlds))
        self.macro_search_horizon_antes = max(0, int(macro_search_horizon_antes))
        self.macro_search_ent_thresh = float(macro_search_ent_thresh)
        self.macro_search_min_margin = float(macro_search_min_margin)
        self.macro_search_se_mult = float(macro_search_se_mult)
        self.macro_search_max_per_game = max(0, int(macro_search_max_per_game))
        self.macro_search_shop_dollars = float(macro_search_shop_dollars)
        self.macro_shop_seq = bool(macro_shop_seq)
        self.macro_seq_depth = max(1, min(4, int(macro_seq_depth)))
        self.macro_early_blind_ante = max(0, int(macro_early_blind_ante))
        self.proposer_model = proposer_model
        self._macro_searches_per_game: dict[int, int] = {}
        self._last_macro_search_round: dict[int, tuple[int, str]] = {}
        self.rng = np.random.default_rng(int(seed) + 123_457)

        self.gmap: dict[str, tuple[int, int, int]] = dict(getattr(self.model, "g", {}))
        self._sc_off: int | None = self.gmap["scalars"][0] if "scalars" in self.gmap else None
        self._vecs: dict[int, BalatroVecEnv] = {}
        self._weights_est: CombatWeightsEstimator | None = (
            CombatWeightsEstimator(
                self.model,
                self.device,
                self.max_workers,
                critic_is_pwin=self.critic_is_pwin,
                value_source=self.value_source,
                amp=self.amp,
            )
            if (self.combat_solver and self.combat_weights)
            else None
        )

        # Telemetry counters
        self.total_searches = 0
        self.round_searches = 0
        self.shop_searches = 0
        self.shop_beam_searches = 0
        self.shop_beam_nodes = 0
        self.shop_beam_verifications = 0
        self.lethal_guard_fixes = 0
        self.combat_solver_overrides = 0
        self.gate_skips = 0
        self.overrides = 0
        self.total_rollout_steps = 0
        self.total_leaf_evals = 0
        self._last_root_decision: dict[int, tuple[int, int]] = {}  # game_id -> (decision_id, action_id)

        # Persistent Async FIFO Macro-Vine rollout pool
        self._mv_next_job_id: int = 0
        self._mv_jobs: dict[int, _MacroVineJob] = {}
        self._mv_queue: deque[tuple[int, int, int, int]] = deque()  # (job_id, ci, w, ws)
        self._mv_vec: BalatroVecEnv | None = None
        self._mv_slot_meta: list[list[Any] | None] = []
        self._mv_free_slots: list[int] = []
        self._mv_last_act: np.ndarray = np.empty(0, dtype=np.int32)
        self._active_seq_plan: dict[int, deque[tuple[int, tuple[int, ...]]]] = {}

    @torch.no_grad()
    def _build_macro_seq_plans_batch(
        self,
        envs: Sequence[BalatroEnv],
        st_list: Sequence[tuple[Any, ...]],
        mask_np: np.ndarray,
        lp_np: np.ndarray,
        greedy_a_np: np.ndarray,
        g_pk_np: np.ndarray,
        proposer_tops: list[list[int]] | None = None,
    ) -> dict[int, list[list[tuple[int, tuple[int, ...]]]]]:
        """Builds up to `macro_search_arms` multi-step `(action, picks)` plans per `Shop` job.

        Deterministic Shop actions (`BUY_*`, `REDEEM_*`, `SELL_*`) are expanded up to `depth=macro_seq_depth`
        in batched `BalatroVecEnv` probes with zero hidden-RNG peeking, unlocking lines such as
        `SELL_JOKER -> BUY_JOKER -> END_SHOP`, `BUY_JOKER -> END_SHOP`, and `REDEEM -> BUY -> END_SHOP`.
        Stochastic actions (`REROLL`, `OPEN_*`, `BUY_USE_*`, `USE_CONS_*`) stay length-1 prefixes so
        each paired CRN world in `_mv_vec` samples independently.
        """
        from ..sim.env import ACTION_INDEX, ACTIONS

        end_shop_id = ACTION_INDEX["END_SHOP"]
        skip_pack_id = ACTION_INDEX["SKIP_PACK"]
        reroll_id = ACTION_INDEX["REROLL"]
        exit_ids = {end_shop_id, skip_pack_id}
        det_shop_ids = {
            ACTION_INDEX[a]
            for a in ACTIONS
            if (a.startswith("BUY_") and not a.startswith("BUY_USE_"))
            or a.startswith(("REDEEM_", "SELL_JOKER_", "SELL_CONS_"))
        }
        buy_redeem_open_ids = {
            ACTION_INDEX[a]
            for a in ACTIONS
            if a.startswith(("BUY_", "REDEEM_", "OPEN_"))
        }
        sell_joker_ids = {ACTION_INDEX[a] for a in ACTIONS if a.startswith("SELL_JOKER_")}
        noise_move_ids = {
            ACTION_INDEX[a]
            for a in ACTIONS
            if a.startswith(("JOKER_RIGHT_", "JOKER_FRONT_", "JOKER_BACK_")) or a == "REORDER_JOKERS"
        }

        max_arms = self.macro_search_arms
        depth = self.macro_seq_depth
        shop_indices = [ji for ji, st in enumerate(st_list) if str(st[0]) == "Shop"]
        out_map: dict[int, list[list[tuple[int, tuple[int, ...]]]]] = {}
        if not self.macro_shop_seq or depth <= 1 or not shop_indices:
            return out_map

        prev_buckets = getattr(self.model, "len_buckets", None)
        try:
            def _step_probe_slots(
                src_envs: list[Any],
                seqs_per_branch: list[list[tuple[int, tuple[int, ...]]]],
                step_idx: int,
            ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
                """Loads `src_envs` into pooled `BalatroVecEnv`, steps `0..step_idx`, returns policy & `V_hat`."""
                nb = len(seqs_per_branch)
                pv = self._ensure_vec(nb)
                sl = list(range(nb))
                pv.load_slots(sl, src_envs, [987_654 + bi for bi in range(nb)])
                cap_pv = pv.num_envs
                last_info: dict[str, np.ndarray] = {}
                done_b = np.zeros(nb, dtype=bool)
                for st_k in range(step_idx + 1):
                    a_b = np.zeros(cap_pv, dtype=np.int32)
                    pk_b = np.full((cap_pv, 5), -1, dtype=np.int32)
                    for bi, sq in enumerate(seqs_per_branch):
                        if st_k < len(sq) and not done_b[bi]:
                            a_b[bi] = int(sq[st_k][0])
                            for kp, pv_x in enumerate(sq[st_k][1][:5]):
                                pk_b[bi, kp] = int(pv_x)
                    o_b, _, t_b, tr_b, info_b = pv.step(a_b, pk_b)
                    done_b |= (t_b[:nb] | tr_b[:nb])
                    last_info = info_b
                if prev_buckets is not None:
                    self.model.len_buckets = 1 if nb <= 64 else prev_buckets
                raw_b = pv.obs_buffer[:nb].copy()
                sel_b = o_b["selection"][:nb].copy()
                obs_b = torch.cat([torch.from_numpy(raw_b).to(self.device), torch.from_numpy(sel_b).to(self.device)], dim=1)
                mask_b_np = last_info["action_mask"][:nb].copy()
                mask_b = torch.from_numpy(mask_b_np).to(self.device)
                spec_b = torch.from_numpy(last_info["sel_spec"][:nb]).to(self.device).long()
                hctx_np_b = np.ascontiguousarray(last_info["hand_ctx"][:nb])
                hctx_b = torch.from_numpy(hctx_np_b).to(self.device)
                with torch.autocast("cuda", torch.bfloat16, enabled=self.amp):
                    out_b = self.model(obs_b, extra=True)
                    logits_b, val_b, hand_h_b, glob_h_b, hand_info_b, joker_h_b = out_b[:6]
                    lp_b, _ = self.model.action_dist(logits_b, glob_h_b, mask_b)
                    ga_b = lp_b.argmax(dim=-1)
                    pk_out_b, _, _ = decode_greedy_picks_batch(
                        self.model, ga_b, spec_b, hctx_b, hctx_np_b,
                        hand_h_b, glob_h_b, hand_info_b, joker_h_b,
                        obs_t=obs_b, pick_fn=self.net.pick_roll, amp=self.amp,
                    )
                    v_b = extract_pwin(
                        self.model, glob_h_b[:, 0], val_b,
                        value_source=self.value_source, critic_is_pwin=self.critic_is_pwin,
                    )
                return (
                    mask_b_np,
                    lp_b.float().cpu().numpy(),
                    ga_b.cpu().numpy().astype(np.int32),
                    pk_out_b.cpu().numpy().astype(np.int32),
                    v_b.float().cpu().numpy().astype(np.float64),
                    done_b,
                )

            # 1) Unroll greedy deterministic shop line (steps 0..depth-1)
            greedy_seqs: dict[int, list[tuple[int, tuple[int, ...]]]] = {}
            for ji in shop_indices:
                ga = int(greedy_a_np[ji])
                gp = tuple(int(p) for p in g_pk_np[ji] if int(p) >= 0)
                greedy_seqs[ji] = [(ga, gp)]

            active_g = [ji for ji in shop_indices if int(greedy_a_np[ji]) in det_shop_ids]
            for s_k in range(1, depth):
                if not active_g:
                    break
                m_g, _, ga_g, gpk_g, _, done_g = _step_probe_slots(
                    [envs[ji] for ji in active_g],
                    [greedy_seqs[ji] for ji in active_g],
                    s_k - 1,
                )
                next_active_g: list[int] = []
                for li, ji in enumerate(active_g):
                    if done_g[li]:
                        continue
                    if not bool(m_g[li, end_shop_id]) and not any(bool(m_g[li, bid]) for bid in det_shop_ids):
                        continue
                    nxt_a = int(ga_g[li])
                    nxt_pk = tuple(int(p) for p in gpk_g[li] if int(p) >= 0)
                    greedy_seqs[ji].append((nxt_a, nxt_pk))
                    if nxt_a in det_shop_ids and nxt_a not in exit_ids:
                        next_active_g.append(ji)
                active_g = next_active_g

            # 2) Build diverse depth-1 root actions per Shop job
            det_d1_branches: list[tuple[int, int, tuple[int, ...], float]] = []
            stoch_exit_arms: dict[int, list[tuple[int, tuple[int, ...], float]]] = {ji: [] for ji in shop_indices}
            for ji in shop_indices:
                m0 = mask_np[ji]
                lp0 = lp_np[ji]
                legal0 = np.flatnonzero(m0)
                ga = int(greedy_a_np[ji])
                gp = tuple(int(p) for p in g_pk_np[ji] if int(p) >= 0)

                d1_aids: list[int] = []
                seen_a: set[int] = set()

                def _add_d1(aid: int) -> None:
                    if 0 <= aid < len(m0) and bool(m0[aid]) and aid not in seen_a:
                        if aid in noise_move_ids and aid != ga:
                            return
                        seen_a.add(aid)
                        d1_aids.append(int(aid))

                _add_d1(ga)
                _add_d1(end_shop_id)
                if proposer_tops is not None and ji < len(proposer_tops):
                    for pa in proposer_tops[ji][:2]:
                        _add_d1(int(pa))
                ranked = [int(a) for a in legal0[np.argsort(-lp0[legal0])] if int(a) not in noise_move_ids]
                for aid in ranked:
                    if len(d1_aids) >= 6:
                        break
                    if aid not in sell_joker_ids:
                        _add_d1(aid)
                sell_added = sum(1 for a in d1_aids if a in sell_joker_ids)
                for aid in ranked:
                    if sell_added >= 2:
                        break
                    if aid in sell_joker_ids:
                        _add_d1(aid)
                        sell_added += 1

                for aid in d1_aids:
                    pks = gp if aid == ga else ()
                    if aid in det_shop_ids:
                        det_d1_branches.append((ji, aid, pks, float(lp0[aid])))
                    else:
                        stoch_exit_arms[ji].append((aid, pks, float(lp0[aid])))

            # 3) Batch-probe all deterministic depth-1 actions -> build depth-2/3 sequences
            seq_pool: dict[int, list[tuple[list[tuple[int, tuple[int, ...]]], float, str]]] = {
                ji: [] for ji in shop_indices
            }
            for ji in shop_indices:
                gseq = greedy_seqs[ji]
                seq_pool[ji].append((gseq, 100.0, "greedy"))
                for aid, pks, lp_val in stoch_exit_arms[ji]:
                    sq = [(aid, pks)]
                    if sq != gseq:
                        tag = "end" if aid == end_shop_id else ("reroll" if aid == reroll_id else "stoch")
                        sc = 5.0 if aid == end_shop_id else float(lp_val)
                        seq_pool[ji].append((sq, sc, tag))

            if det_d1_branches:
                m1, lp1, ga1, gpk1, v1, done1 = _step_probe_slots(
                    [envs[b[0]] for b in det_d1_branches],
                    [[(b[1], b[2])] for b in det_d1_branches],
                    0,
                )
                d2_to_probe: list[tuple[int, list[tuple[int, tuple[int, ...]]], float, str]] = []
                for bi, (ji, a0, pk0, lp0_val) in enumerate(det_d1_branches):
                    if done1[bi]:
                        continue
                    v_base = float(v1[bi])
                    seq1 = [(a0, pk0)]
                    n_a1 = int(ga1[bi])
                    n_pk1 = tuple(int(p) for p in gpk1[bi] if int(p) >= 0)
                    seq_g = seq1 + [(n_a1, n_pk1)]
                    tag_g = "sell_buy" if (a0 in sell_joker_ids and n_a1 in buy_redeem_open_ids) else "det"
                    if depth >= 3 and n_a1 in det_shop_ids:
                        d2_to_probe.append((ji, seq_g, v_base + 0.015 * (lp0_val + float(lp1[bi, n_a1])), tag_g))
                    else:
                        seq_pool[ji].append((seq_g, v_base + 0.015 * (lp0_val + float(lp1[bi, n_a1])), tag_g))

                    if bool(m1[bi, end_shop_id]) and n_a1 != end_shop_id and a0 not in sell_joker_ids:
                        seq_pool[ji].append((seq1 + [(end_shop_id, ())], v_base + 0.015 * (lp0_val + float(lp1[bi, end_shop_id])), "buy_end"))

                    m0 = mask_np[ji]
                    unlocked = [
                        int(a) for a in np.flatnonzero(m1[bi] & ~m0)
                        if int(a) in buy_redeem_open_ids
                    ]
                    if not unlocked and a0 in sell_joker_ids:
                        unlocked = [int(a) for a in np.flatnonzero(m1[bi]) if int(a) in buy_redeem_open_ids]
                    if unlocked:
                        unlocked.sort(key=lambda a: float(lp1[bi, a]), reverse=True)
                        best_u = unlocked[0]
                        if best_u != n_a1:
                            seq_u = seq1 + [(best_u, ())]
                            u_tag = "sell_buy" if a0 in sell_joker_ids else "det_unlock"
                            if depth >= 3 and best_u in det_shop_ids:
                                d2_to_probe.append((ji, seq_u, v_base + 0.015 * (lp0_val + float(lp1[bi, best_u])) + 0.02, u_tag))
                            else:
                                seq_pool[ji].append((seq_u, v_base + 0.015 * (lp0_val + float(lp1[bi, best_u])) + 0.02, u_tag))

                if d2_to_probe:
                    m2, _, ga2, gpk2, v2, done2 = _step_probe_slots(
                        [envs[b[0]] for b in d2_to_probe],
                        [b[1] for b in d2_to_probe],
                        1,
                    )
                    for bi2, (ji, sq2, sc2, tg2) in enumerate(d2_to_probe):
                        if done2[bi2]:
                            seq_pool[ji].append((sq2, sc2, tg2))
                            continue
                        n_a2 = int(ga2[bi2])
                        n_pk2 = tuple(int(p) for p in gpk2[bi2] if int(p) >= 0)
                        seq_pool[ji].append((sq2 + [(n_a2, n_pk2)], float(v2[bi2]) + 0.01, tg2))
                        if bool(m2[bi2, end_shop_id]) and n_a2 != end_shop_id:
                            seq_pool[ji].append((sq2 + [(end_shop_id, ())], float(v2[bi2]) + 0.012, tg2))

            # 4) Select up to `max_arms` diverse sequences per Shop job (Arm 0 = greedy_seq)
            for ji in shop_indices:
                pool = seq_pool[ji]
                seen_keys: set[tuple[tuple[int, tuple[int, ...]], ...]] = {tuple(greedy_seqs[ji])}
                rest = sorted(pool[1:], key=lambda x: x[1], reverse=True)
                selected_list: list[list[tuple[int, tuple[int, ...]]]] = [greedy_seqs[ji]]
                for want_tag in ("end", "sell_buy", "reroll", "buy_end"):
                    if len(selected_list) >= max_arms:
                        break
                    for sq, _sc, tg in rest:
                        k_sq = tuple(sq)
                        if tg == want_tag and k_sq not in seen_keys:
                            seen_keys.add(k_sq)
                            selected_list.append(sq)
                            break
                for sq, _sc, _tg in rest:
                    if len(selected_list) >= max_arms:
                        break
                    k_sq = tuple(sq)
                    if k_sq not in seen_keys:
                        seen_keys.add(k_sq)
                        selected_list.append(sq)
                out_map[ji] = selected_list
        finally:
            if prev_buckets is not None:
                self.model.len_buckets = prev_buckets

        return out_map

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
                joker_filters=bool(getattr(self.model, "joker_filters", False)),
                obs_hide_face_down=True,
                disable_softlocks=True,
            )
            self._vecs[cap] = vec
        return vec

    def close(self) -> None:
        for vec in self._vecs.values():
            vec.close()
        self._vecs.clear()
        if self._mv_vec is not None:
            self._mv_vec.close()
            self._mv_vec = None
        self._mv_jobs.clear()
        self._mv_queue.clear()
        self._mv_slot_meta.clear()
        self._mv_free_slots.clear()
        self._mv_last_act = np.empty(0, dtype=np.int32)

    @staticmethod
    def _should_trigger_shop_beam(
        st_name: str,
        mask_np: np.ndarray,
        conf: float,
        obs_row: np.ndarray | None,
        gmap: dict[str, tuple[int, int, int]] | None,
        *,
        allow_bs_skip: bool = False,
        skip_prob: float = 0.0,
    ) -> bool:
        """Tight Stage D gating: trigger intra-shop beam search only on decision-critical states."""
        if obs_row is None or gmap is None:
            return st_name in ("Shop", "Pack") or (
                allow_bs_skip and st_name == "BlindSelect" and bool(mask_np[_SKIP_BLIND_ID])
            )
        sc_off = gmap["scalars"][0] if "scalars" in gmap else -1
        dollars = float(obs_row[sc_off + 12]) if sc_off >= 0 else 0.0
        p_clear_boss = 1.0
        p_clear_next = 1.0
        if "shop_cap_ctx" in gmap:
            sp_off = gmap["shop_cap_ctx"][0]
            if float(obs_row[sp_off]) > 0.5:
                p_clear_boss = float(obs_row[sp_off + 3])
                p_clear_next = float(obs_row[sp_off + 6])
        if st_name == "Shop":
            return (conf < 0.85) and ((p_clear_boss < 0.85) or (p_clear_next < 0.90) or (dollars >= 15.0))
        if st_name == "Pack":
            return conf < 0.85
        if st_name == "BlindSelect":
            if bool(mask_np[_REROLL_BOSS_ID]):
                return True
            if allow_bs_skip and bool(mask_np[_SKIP_BLIND_ID]):
                if "blind_tags" in gmap and sc_off >= 0:
                    bt_off = gmap["blind_tags"][0]
                    on_deck = int(round(float(obs_row[sc_off + 26])))
                    tag_id = int(round(float(obs_row[bt_off]))) if on_deck == 1 else (
                        int(round(float(obs_row[bt_off + 1]))) if on_deck == 2 else 0
                    )
                    if tag_id in _STRONG_SKIP_TAG_IDS or skip_prob >= 0.05:
                        return True
                elif skip_prob >= 0.05 or conf < 0.75:
                    return True
            if bool(mask_np[_REORDER_ID]) and has_utility_reorder_opp(obs_row, gmap):
                return True
        return False

    @staticmethod
    def _reorder_justified(obs_row: np.ndarray, gmap: dict[str, tuple[int, int, int]]) -> bool:
        """True when active `Blueprint`/`Brainstorm` utility copier alternatives exist (decoupled from `shop_cap_ctx`)."""
        return bool(has_utility_reorder_opp(obs_row, gmap))

    @staticmethod
    def _has_hand1_dna_sixth_conflict(obs_row: np.ndarray, gmap: dict[str, tuple[int, int, int]]) -> bool:
        """True on Hand 1 when DNA or Sixth Sense (with an un-debuffed 6 in hand) could want a 1-card play."""
        if "scalars" not in gmap or "jokers" not in gmap:
            return False
        sc_off = gmap["scalars"][0]
        if float(obs_row[sc_off + 34]) > 0.5:
            return False
        jk_off, jk_r, jk_c = gmap["jokers"]
        jmat = obs_row[jk_off : jk_off + jk_r * jk_c].reshape(jk_r, jk_c)
        active_cids = {int(round(float(r[1]))) for r in jmat if r[0] > 0.5 and r[6] < 0.5}
        if _DNA_CID in active_cids:
            return True
        if _SIXTH_CID in active_cids and "hand" in gmap:
            hd_off, hd_r, hd_c = gmap["hand"]
            hmat = obs_row[hd_off : hd_off + hd_r * hd_c].reshape(hd_r, hd_c)
            for r in hmat:
                if r[0] > 0.5 and r[6] < 0.5 and r[7] < 0.5 and int(round(float(r[1]))) != _STONE_CID and int(round(float(r[2]))) == 6:
                    return True
        return False

    def _extract_guaranteed_lethal_cand(
        self,
        obs_row: np.ndarray,
        mask_1d: np.ndarray,
        spec_row: np.ndarray,
        hctx_row: np.ndarray,
    ) -> MacroCandidate | None:
        """Extracts Rust's guaranteed-lethal `(PLAY_*, rust_mask_picks)` candidate if available."""
        gmap = self.gmap
        if "tactical_ctx" not in gmap or "play_preview" not in gmap or "play_masks" not in gmap:
            return None
        tc_off = gmap["tactical_ctx"][0]
        if float(obs_row[tc_off]) <= 0.5:
            return None
        pp_off, pp_r, pp_c = gmap["play_preview"]
        pm_off, pm_r, pm_c = gmap["play_masks"]
        pp = obs_row[pp_off : pp_off + pp_r * pp_c].reshape(pp_r, pp_c)
        pm = obs_row[pm_off : pm_off + pm_r * pm_c].reshape(pm_r, pm_c)

        best_ht = int(round(float(obs_row[tc_off + 6]) * 12.0)) - 1
        cand_hts: list[int] = []
        if 0 <= best_ht < 12:
            cand_hts.append(best_ht)
        for ht in range(12):
            if ht != best_ht and pp[ht, 3] > 0.5:
                cand_hts.append(ht)

        sel_vmap = self.model.sel_vmap
        for ht in cand_hts:
            if pp[ht, 3] <= 0.5:
                continue
            aid = _PLAY_HAND_IDS[ht]
            if not bool(mask_1d[aid]):
                continue
            row_m = pm[ht]
            if not (row_m > 0.5).any():
                continue
            forced = {h for h in range(24) if ((int(hctx_row[h]) >> 9) & 1) != 0}
            picks = tuple(h for h in range(24) if row_m[h] > 0.5 and h not in forced)
            vi = int(sel_vmap[aid].item())
            if vi >= 0:
                lo, hi, elig = (int(spec_row[vi, 0]), int(spec_row[vi, 1]), int(spec_row[vi, 2]))
                sp4 = (vi, lo, hi, elig)
            else:
                sp4 = (-1, 0, -1, 0)
            pm5 = (int(HS.STOP_BIT | HS.RUST_MASK_BIT), int(HS.STOP_BIT), int(HS.STOP_BIT), int(HS.STOP_BIT), int(HS.STOP_BIT))
            return MacroCandidate(action=aid, picks=picks, sel_spec=sp4, pick_masks=pm5)
        return None

    @staticmethod
    def _classify_state(
        st_name: str,
        mask_np: np.ndarray,
        is_term: bool,
        run_won: bool,
        *,
        search_rounds: bool,
        search_shops: bool,
        shop_beam: bool = False,
        shop_beam_round_gate: bool = True,
        allow_bs_skip: bool = False,
        conf: float = 0.0,
        shop_conf_thresh: float = 0.80,
        skip_prob: float = 0.0,
        risk_gate: bool = True,
        obs_row: np.ndarray | None = None,
        gmap: dict[str, tuple[int, int, int]] | None = None,
        macro_vine_search: bool = False,
        macro_search_max_ante: int = 5,
        macro_search_ent_thresh: float = 0.35,
        macro_search_shop_dollars: float = 0.0,
        macro_early_blind_ante: int = 0,
        proposer_disagrees: bool = False,
        ante: int = 1,
        ent: float = 0.0,
    ) -> str | None:
        """Returns `'round'`, `'shop'`, `'shop_beam'`, `'macro_vine'`, or `None` if state should run greedy directly."""
        if is_term or run_won:
            return None
        legal_n = int(mask_np.sum())
        if legal_n <= 1:
            return None
        if st_name == "SelectingHand" and search_rounds:
            if obs_row is not None and gmap is not None:
                tc_off = gmap["tactical_ctx"][0] if "tactical_ctx" in gmap else -1
                sc_off = gmap["scalars"][0] if "scalars" in gmap else -1
                lethal_avail = bool(tc_off >= 0 and float(obs_row[tc_off]) > 0.5)
                hands_left = float(obs_row[sc_off + 13]) if sc_off >= 0 else 4.0
                if shop_beam and shop_beam_round_gate:
                    if lethal_avail or hands_left > 2.5:
                        return None
                elif risk_gate and lethal_avail:
                    if not (
                        (bool(mask_np[_REORDER_ID]) and has_utility_reorder_opp(obs_row, gmap))
                        or BatchedSearchEngine._has_hand1_dna_sixth_conflict(obs_row, gmap)
                    ):
                        return None
            return "round"
        if macro_vine_search:
            if st_name in ("Shop", "Pack", "BlindSelect") and int(ante) <= int(macro_search_max_ante):
                is_boss_reroll = st_name == "BlindSelect" and bool(mask_np[_REROLL_BOSS_ID])
                is_strong_tag = False
                if (
                    st_name == "BlindSelect"
                    and bool(mask_np[_SKIP_BLIND_ID])
                    and obs_row is not None
                    and gmap is not None
                    and "blind_tags" in gmap
                    and "scalars" in gmap
                ):
                    sc_off = gmap["scalars"][0]
                    bt_off = gmap["blind_tags"][0]
                    on_deck = int(round(float(obs_row[sc_off + 26])))
                    tag_id = int(round(float(obs_row[bt_off]))) if on_deck == 1 else (
                        int(round(float(obs_row[bt_off + 1]))) if on_deck == 2 else 0
                    )
                    is_strong_tag = tag_id in _STRONG_SKIP_TAG_IDS
                is_skip_opp = (
                    st_name == "BlindSelect"
                    and bool(mask_np[_SKIP_BLIND_ID])
                    and (
                        skip_prob >= 0.05
                        or is_strong_tag
                        or ent >= macro_search_ent_thresh
                        or (macro_early_blind_ante > 0 and int(ante) <= int(macro_early_blind_ante) and (skip_prob >= 0.02 or ent >= 0.30))
                    )
                )
                is_early_shop = (
                    st_name == "Shop"
                    and macro_early_blind_ante > 0
                    and int(ante) <= int(macro_early_blind_ante)
                    and ent >= 0.15
                )
                is_rich_shop = (
                    st_name == "Shop"
                    and float(macro_search_shop_dollars) > 0.0
                    and obs_row is not None
                    and gmap is not None
                    and "scalars" in gmap
                    and float(obs_row[gmap["scalars"][0] + 12]) >= float(macro_search_shop_dollars)
                )
                if ent >= macro_search_ent_thresh or is_boss_reroll or is_skip_opp or is_early_shop or is_rich_shop or proposer_disagrees:
                    return "macro_vine"
            return None
        if shop_beam:
            if st_name in ("Shop", "Pack", "BlindSelect") and BatchedSearchEngine._should_trigger_shop_beam(
                st_name, mask_np, conf, obs_row, gmap, allow_bs_skip=allow_bs_skip, skip_prob=skip_prob
            ):
                return "shop_beam"
            return None
        if search_shops:
            if st_name in ("Shop", "Pack"):
                if obs_row is None or gmap is None or conf < shop_conf_thresh:
                    return "shop"
                if bool(mask_np[_REORDER_ID]) and has_utility_reorder_opp(obs_row, gmap):
                    return "shop"
                return None
            if st_name == "BlindSelect":
                if bool(mask_np[_REROLL_BOSS_ID]):
                    return "shop"
                if (
                    bool(mask_np[_REORDER_ID])
                    and obs_row is not None
                    and gmap is not None
                    and has_utility_reorder_opp(obs_row, gmap)
                ):
                    return "shop"
                if bool(mask_np[_SKIP_BLIND_ID]):
                    if obs_row is not None and gmap is not None and "blind_tags" in gmap and "scalars" in gmap:
                        sc_off = gmap["scalars"][0]
                        bt_off = gmap["blind_tags"][0]
                        on_deck = int(round(float(obs_row[sc_off + 26])))
                        tag_id = int(round(float(obs_row[bt_off]))) if on_deck == 1 else (
                            int(round(float(obs_row[bt_off + 1]))) if on_deck == 2 else 0
                        )
                        if tag_id in _STRONG_SKIP_TAG_IDS or skip_prob >= 0.05:
                            return "shop"
                    elif skip_prob >= 0.05 or conf < min(0.75, shop_conf_thresh):
                        return "shop"
        return None

    @torch.no_grad()
    def _kl_interior_shop_select(
        self,
        vec: BalatroVecEnv,
        kl_locs: list[int],
        cont_slots: list[int],
        slot_task: list[_RolloutTask | None],
        mask_cont_np: np.ndarray,
        lp_cont_np: np.ndarray,
        v_curr_kl: np.ndarray,
        obs_t: torch.Tensor,
        spec_t: torch.Tensor,
        hctx_t: torch.Tensor,
        hctx_np: np.ndarray,
        hand_h: torch.Tensor,
        glob_h: torch.Tensor,
        hand_info: tuple[torch.Tensor, ...],
        joker_h: torch.Tensor,
        a_np: np.ndarray,
        pk_np: np.ndarray,
        *,
        use_amp: bool,
    ) -> None:
        """Selects KL-regularized interior shop/pack actions via fast Rayon 1-step probes (`tau = shop_kl_tau`)."""
        probe_locs: list[int] = []
        probe_slots: list[int] = []
        probe_aids: list[int] = []
        loc_spans: list[tuple[int, int, int, int]] = []  # (k_pos, loc, s0, s1)

        for k_pos, loc in enumerate(kl_locs):
            m_row = mask_cont_np[loc]
            legal = np.flatnonzero(m_row)
            if len(legal) < 2:
                continue
            order = legal[np.argsort(-lp_cont_np[loc, legal])]
            top_aids = [int(a) for a in order[: self.shop_kl_top_k]]
            for exit_id in (_END_SHOP_ID, _SKIP_PACK_ID):
                if exit_id < m_row.shape[0] and bool(m_row[exit_id]) and exit_id not in top_aids:
                    top_aids[-1] = exit_id
                    break
            s0 = len(probe_slots)
            s_i = cont_slots[loc]
            for aid in top_aids:
                probe_locs.append(loc)
                probe_slots.append(s_i)
                probe_aids.append(aid)
            loc_spans.append((k_pos, loc, s0, len(probe_slots)))

        if not probe_slots:
            return

        sel_vmap_np = self.model.sel_vmap.cpu().numpy()
        need_ptr = [pos for pos, aid in enumerate(probe_aids) if int(sel_vmap_np[aid]) >= 0]
        pk_probe_np = np.full((len(probe_slots), 5), -1, dtype=np.int32)
        if need_ptr:
            loc_t = torch.tensor([probe_locs[pos] for pos in need_ptr], device=self.device, dtype=torch.long)
            aid_t = torch.tensor([probe_aids[pos] for pos in need_ptr], device=self.device, dtype=torch.long)
            pk_sub_t, _, _ = decode_greedy_picks_batch(
                self.model,
                aid_t,
                spec_t.index_select(0, loc_t),
                hctx_t.index_select(0, loc_t),
                hctx_np[np.asarray([probe_locs[pos] for pos in need_ptr], dtype=np.int64)],
                hand_h.index_select(0, loc_t),
                glob_h.index_select(0, loc_t),
                tuple(t.index_select(0, loc_t) for t in hand_info),
                joker_h.index_select(0, loc_t),
                obs_t=obs_t.index_select(0, loc_t),
                pick_fn=self.net.pick_roll,
                amp=use_amp,
            )
            pk_sub_np = np.ascontiguousarray(pk_sub_t.cpu().numpy(), dtype=np.int32)
            for sub_i, orig_pos in enumerate(need_ptr):
                pk_probe_np[orig_pos] = pk_sub_np[sub_i]
        slots_arr = np.asarray(probe_slots, dtype=np.int32)
        acts_arr = np.asarray(probe_aids, dtype=np.int32)
        o_c, s_c, term_c, won_c = vec.probe_children(slots_arr, acts_arr, pk_probe_np)

        v_child = np.where(won_c, 1.0, 0.0).astype(np.float64)
        alive = np.flatnonzero(~term_c)
        if len(alive) > 0:
            self.total_leaf_evals += len(alive)
            raw_c = torch.from_numpy(o_c[alive]).to(self.device)
            sel_c = torch.from_numpy(s_c[alive]).to(self.device)
            obs_c_t = torch.cat([raw_c, sel_c], dim=1)
            sf_c = None
            if getattr(self.model, "critic_folds", None) is not None or self.critic_fold_models:
                gids_c = [
                    slot_task[probe_slots[idx]].game_id  # type: ignore[union-attr]
                    for idx in alive
                ]
                sf_c = torch.tensor(gids_c, device=self.device, dtype=torch.long)
            v_alive = predict_pwin_from_obs(
                self.model,
                obs_c_t,
                amp=use_amp,
                value_source=self.value_source,
                critic_is_pwin=self.critic_is_pwin,
                seed_folds=sf_c,
                critic_fold_models=self.critic_fold_models,
                lcb_beta=self.critic_lcb_beta,
            )
            v_child[alive] = v_alive.float().cpu().numpy()

        inv_tau = 1.0 / max(1e-4, self.shop_kl_tau)
        for k_pos, loc, s0, s1 in loc_spans:
            s_i = cont_slots[loc]
            t = slot_task[s_i]
            assert t is not None
            adv = np.clip(v_child[s0:s1] - float(v_curr_kl[k_pos]), -0.25, 0.25)
            log_q = lp_cont_np[loc, acts_arr[s0:s1]].astype(np.float64) + adv * inv_tau
            if not self.use_gumbel_noise:
                pick_idx = int(np.argmax(log_q))
            else:
                log_q -= float(np.max(log_q))
                p_q = np.exp(log_q)
                p_sum = float(p_q.sum())
                if p_sum > 0.0 and math.isfinite(p_sum):
                    p_q /= p_sum
                    u = _det_uniform(t.world_seed, t.steps_taken)
                    pick_idx = min(len(p_q) - 1, int(np.searchsorted(np.cumsum(p_q), u, side="right")))
                else:
                    pick_idx = 0
            a_np[s_i] = int(acts_arr[s0 + pick_idx])
            pk_np[s_i] = pk_probe_np[s0 + pick_idx]

    @torch.no_grad()
    def _act_split_combat(
        self,
        obs_t: torch.Tensor,
        mask_t: torch.Tensor,
        spec_t: torch.Tensor,
        hctx_t: torch.Tensor,
        hctx_np: np.ndarray,
        obs_np_sub: np.ndarray,
        *,
        use_amp: bool,
        greedy: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Acts cleanly with frozen `self.combat_model` on `SelectingHand` and `self.model` on Macro."""
        if self.combat_model is None or self._sc_off is None:
            a_sub, _, _, pk_sub, _, _ = self.model.act(
                obs_t,
                mask_t,
                spec_t,
                hctx_t,
                hctx_np,
                amp=use_amp,
                pick_fn=self.net.pick_roll,
                greedy=greedy,
            )
            apk = torch.cat([a_sub[:, None], pk_sub], dim=1).cpu().numpy()
            return np.ascontiguousarray(apk[:, 0], dtype=np.int32), np.ascontiguousarray(apk[:, 1:], dtype=np.int32)

        n_c = int(obs_t.shape[0])
        is_sh = np.argmax(obs_np_sub[:, self._sc_off : self._sc_off + 10], axis=1) == 1
        a_out = np.zeros(n_c, dtype=np.int32)
        pk_out = np.full((n_c, 5), -1, dtype=np.int32)
        mac_idx = np.flatnonzero(~is_sh)
        if len(mac_idx) > 0:
            m_t = torch.from_numpy(mac_idx.astype(np.int64)).to(self.device)
            a_m, _, _, pk_m, _, _ = self.model.act(
                obs_t.index_select(0, m_t),
                mask_t.index_select(0, m_t),
                spec_t.index_select(0, m_t),
                hctx_t.index_select(0, m_t),
                hctx_np[mac_idx],
                amp=use_amp,
                pick_fn=self.net.pick_roll,
                greedy=greedy,
            )
            apk_m = torch.cat([a_m[:, None], pk_m], dim=1).cpu().numpy()
            a_out[mac_idx] = apk_m[:, 0]
            pk_out[mac_idx] = apk_m[:, 1:]

        sh_idx = np.flatnonzero(is_sh)
        if len(sh_idx) > 0:
            s_t = torch.from_numpy(sh_idx.astype(np.int64)).to(self.device)
            cm_was_tr = self.combat_model.training
            cm_prev_b = getattr(self.combat_model, "len_buckets", 1)
            self.combat_model.eval()
            try:
                if hasattr(self.combat_model, "len_buckets"):
                    self.combat_model.len_buckets = 1 if len(sh_idx) <= 64 else cm_prev_b
                a_s, _, _, pk_s, _, _ = self.combat_model.act(
                    obs_t.index_select(0, s_t),
                    mask_t.index_select(0, s_t),
                    spec_t.index_select(0, s_t),
                    hctx_t.index_select(0, s_t),
                    hctx_np[sh_idx],
                    amp=use_amp,
                    greedy=greedy,
                )
            finally:
                if hasattr(self.combat_model, "len_buckets"):
                    self.combat_model.len_buckets = cm_prev_b
                if cm_was_tr:
                    self.combat_model.train()
            apk_s = torch.cat([a_s[:, None], pk_s], dim=1).cpu().numpy()
            a_out[sh_idx] = apk_s[:, 0]
            pk_out[sh_idx] = apk_s[:, 1:]
        return a_out, pk_out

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
        sc_off = self._sc_off
        has_folds = getattr(self.model, "critic_folds", None) is not None

        def record(t: _RolloutTask, q_score: float, cleared: bool, frac: float) -> None:
            out.setdefault((t.game_slot, t.cand_idx), []).append((float(q_score), bool(cleared), float(frac)))

        pending_leaves: list[tuple[_RolloutTask, np.ndarray, np.ndarray, bool, float]] = []

        def flush_leaves() -> None:
            if not pending_leaves:
                return
            self.total_leaf_evals += len(pending_leaves)
            raw_l = torch.from_numpy(np.stack([x[1] for x in pending_leaves], axis=0)).to(self.device)
            sel_l = torch.from_numpy(np.stack([x[2] for x in pending_leaves], axis=0)).to(self.device)
            obs_l = torch.cat([raw_l, sel_l], dim=1)
            sf_leaf = None
            if has_folds or self.critic_fold_models:
                sf_leaf = torch.tensor(
                    [x[0].game_id for x in pending_leaves],
                    device=self.device,
                    dtype=torch.long,
                )
            pwin_t = predict_pwin_from_obs(
                self.model,
                obs_l,
                amp=use_amp,
                value_source=self.value_source,
                critic_is_pwin=self.critic_is_pwin,
                seed_folds=sf_leaf,
                critic_fold_models=self.critic_fold_models,
                lcb_beta=self.critic_lcb_beta,
            )
            for (t_l, _, _, cl_l, fr_l), pv in zip(pending_leaves, pwin_t.tolist()):
                if t_l.mode == "round":
                    q_val_l = (0.05 + 0.95 * float(pv)) if cl_l else (0.04 * float(pv) + 1e-3 * float(fr_l))
                else:
                    q_val_l = float(pv)
                record(t_l, q_val_l, cl_l, fr_l)
            pending_leaves.clear()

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
                    if self._weights_est is not None:
                        inv_m = np.zeros(cap, dtype=bool)
                        inv_m[np.asarray(load_idx, dtype=np.int64)] = True
                        self._weights_est.invalidate(inv_m)

                active_slots = [i for i, t in enumerate(slot_task) if t is not None]
                if not active_slots:
                    break

                # 2. Prepare actions: first-step uses exact root candidate, continuing steps use policy / KL lookahead
                a_np = np.zeros(cap, dtype=np.int32)
                pk_np = np.full((cap, 5), -1, dtype=np.int32)
                cont_slots: list[int] = []
                obs_buf = vec.obs_buffer
                vec_masks = vec._masks.view(bool)

                for i in active_slots:
                    t = slot_task[i]
                    assert t is not None
                    if t.just_loaded:
                        a_np[i] = t.action
                        for k_p, pv in enumerate(t.picks[:5]):
                            pk_np[i, k_p] = pv
                        t.just_loaded = False
                        continue
                    if t.force_cashout and vec_masks[i, _CASH_OUT_ID]:
                        a_np[i] = _CASH_OUT_ID
                        t.force_cashout = False
                        continue
                    t.force_cashout = False

                    st_i, _, _, _ = _blind_progress(obs_buf[i], sc_off)
                    if st_i not in (3, 4, 5, 6, 7, 8):
                        t.shop_steps = 0
                    elif t.mode == "shop" and t.shop_steps >= self.max_shop_interior_steps:
                        if vec_masks[i, _END_SHOP_ID]:
                            a_np[i] = _END_SHOP_ID
                            t.shop_steps += 1
                            continue
                        if vec_masks[i, _SKIP_PACK_ID]:
                            a_np[i] = _SKIP_PACK_ID
                            t.shop_steps += 1
                            continue
                    cont_slots.append(i)

                if cont_slots:
                    if hasattr(self.model, "len_buckets"):
                        self.model.len_buckets = 1 if len(cont_slots) <= 64 else prev_buckets
                    c_arr = np.asarray(cont_slots, dtype=np.int64)
                    mask_cont_np = vec_masks[c_arr].copy()
                    kl_locs: list[int] = []
                    combat_mask_arr = np.zeros(cap, dtype=np.uint8)

                    for loc, s_i in enumerate(cont_slots):
                        t = slot_task[s_i]
                        assert t is not None
                        st_i, prog_now, _, _ = _blind_progress(obs_buf[s_i], sc_off)
                        if t.mode == "shop":
                            if st_i == 0 and t.forbid_first_skip and prog_now == t.prog_0 and mask_cont_np[loc, _SELECT_BLIND_ID]:
                                mask_cont_np[loc, _SKIP_BLIND_ID] = False
                                if t.steps_taken >= 1:
                                    mask_cont_np[loc, _REORDER_ID] = False
                                if not mask_cont_np[loc].any():
                                    mask_cont_np[loc] = vec_masks[s_i]
                            if (
                                self.shop_kl_tau > 0.0
                                and prog_now == t.prog_0
                                and st_i in (3, 4, 5, 6, 7, 8)
                                and t.shop_steps < self.shop_kl_depth
                                and int(mask_cont_np[loc].sum()) >= 2
                            ):
                                kl_locs.append(loc)
                            if st_i in (3, 4, 5, 6, 7, 8):
                                t.shop_steps += 1
                        # Prevent back-to-back REORDER_JOKERS compositions inside rollouts immediately after root reorder
                        if t.action == _REORDER_ID and t.steps_taken == 1 and _REORDER_ID < mask_cont_np.shape[1] and int(mask_cont_np[loc].sum()) > 1:
                            mask_cont_np[loc, _REORDER_ID] = False
                        want_rollout_solver = (
                            (st_i == 1 and (t.mode == "round" or self.full_combat))
                            or (st_i == 0 and bool(mask_cont_np[loc, _REORDER_ID]) and has_utility_reorder_opp(obs_buf[s_i], self.gmap))
                        )
                        if want_rollout_solver and not (
                            t.mode == "shop" and st_i == 0 and prog_now == t.prog_0 and t.action == _REORDER_ID
                        ):
                            combat_mask_arr[s_i] = 1

                    raw_t = torch.from_numpy(obs_buf[c_arr]).to(self.device)
                    sel_t = torch.from_numpy(vec._sel[c_arr]).to(self.device)
                    obs_t = torch.cat([raw_t, sel_t], dim=1)
                    mask_t = torch.from_numpy(mask_cont_np).to(self.device)
                    spec_t = torch.from_numpy(vec._specs[c_arr]).to(self.device).long()
                    hctx_np = vec._hctx[c_arr]
                    hctx_t = torch.from_numpy(hctx_np).to(self.device)

                    if kl_locs:
                        with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                            out_c = (
                                self.model(obs_t, extra=True, return_folds=True)
                                if has_folds
                                else self.model(obs_t, extra=True)
                            )
                            logits_c, val_c, hand_h_c, glob_h_c, hand_info_c, joker_h_c = out_c[:6]
                            fold_lg_c = out_c[6] if (has_folds and len(out_c) > 6) else None
                            lp_c, _ = self.model.action_dist(logits_c, glob_h_c, mask_t)
                        a_sub = lp_c.argmax(-1)
                        pk_sub, _, _, _ = self.model.decode_action_picks(
                            obs_t,
                            a_sub,
                            spec_t,
                            hctx_t,
                            hctx_np,
                            hand_h_c,
                            glob_h_c,
                            hand_info_c,
                            joker_h_c,
                            amp=use_amp,
                            pick_fn=self.net.pick_roll,
                            greedy=True,
                            record=True,
                        )
                        apk = torch.cat([a_sub[:, None], pk_sub], dim=1).cpu().numpy()
                        a_np[c_arr] = apk[:, 0]
                        pk_np[c_arr] = np.ascontiguousarray(apk[:, 1:], dtype=np.int32)

                        kl_idx_t = torch.tensor(kl_locs, device=self.device, dtype=torch.long)
                        if self.critic_fold_models:
                            sf_kl = torch.tensor(
                                [slot_task[cont_slots[l]].game_id for l in kl_locs],  # type: ignore[union-attr]
                                device=self.device,
                                dtype=torch.long,
                            )
                            v_curr_t = predict_pwin_from_obs(
                                self.model,
                                obs_t.index_select(0, kl_idx_t),
                                amp=use_amp,
                                value_source=self.value_source,
                                critic_is_pwin=self.critic_is_pwin,
                                seed_folds=sf_kl,
                                critic_fold_models=self.critic_fold_models,
                                lcb_beta=self.critic_lcb_beta,
                            )
                        elif has_folds and fold_lg_c is not None and (
                            self.value_source == "value" or self.critic_is_pwin or getattr(self.model, "critic_type", "") == "hl_gauss_pwin"
                        ):
                            sf_kl = torch.tensor(
                                [slot_task[cont_slots[l]].game_id for l in kl_locs],  # type: ignore[union-attr]
                                device=self.device,
                                dtype=torch.long,
                            )
                            v_f_c = self.model.critic_folds.values_from_logits(fold_lg_c.index_select(0, kl_idx_t))
                            v_curr_t = self.model.critic_folds.aggregate_lcb(
                                v_f_c, sf_kl, lcb_beta=self.critic_lcb_beta
                            ).clamp(0.0, 1.0)
                        else:
                            v_curr_t = extract_pwin(
                                self.model,
                                glob_h_c.index_select(0, kl_idx_t)[:, 0],
                                val_c.index_select(0, kl_idx_t),
                                value_source=self.value_source,
                                critic_is_pwin=self.critic_is_pwin,
                            )
                        self._kl_interior_shop_select(
                            vec,
                            kl_locs,
                            cont_slots,
                            slot_task,
                            mask_cont_np,
                            lp_c.float().cpu().numpy(),
                            v_curr_t.float().cpu().numpy(),
                            obs_t,
                            spec_t,
                            hctx_t,
                            hctx_np,
                            hand_h_c,
                            glob_h_c,
                            hand_info_c,
                            joker_h_c,
                            a_np,
                            pk_np,
                            use_amp=use_amp,
                        )
                    else:
                        acts_r, pks_r = self._act_split_combat(
                            obs_t,
                            mask_t,
                            spec_t,
                            hctx_t,
                            hctx_np,
                            obs_buf[c_arr],
                            use_amp=use_amp,
                            greedy=True,
                        )
                        a_np[c_arr] = acts_r
                        pk_np[c_arr] = pks_r

                    if self.combat_solver and combat_mask_arr.any():
                        w_np = (
                            self._weights_est.get_weights(
                                vec.obs_buffer,
                                vec._sel,
                                active_mask=(combat_mask_arr > 0),
                            )
                            if self._weights_est is not None
                            else None
                        )
                        vec.apply_combat_solver(
                            a_np,
                            pk_np,
                            combat_mask_arr,
                            full_combat=self.full_combat,
                            weights=w_np,
                        )

                # 3. Step all active workers in parallel on Rayon
                self.total_rollout_steps += len(active_slots)
                o, _, term, trunc, info = vec.step(a_np, pk_np)
                statuses = vec.game_statuses() if sc_off is None else None

                # 4. Detect finished workers & batch non-terminal leaf states for unified GPU P(win) evaluation
                obs_buf = vec.obs_buffer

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
                        prog_now = int(round(float(obs_buf[i, sc_off + 11]))) + int(round(float(obs_buf[i, sc_off + 33])))
                        chips = float(obs_buf[i, sc_off + 15])
                        blind_chips = float(obs_buf[i, sc_off + 16])
                        rwon = bool(obs_buf[i, sc_off + 45] > 0.5)
                        is_term = st_idx == 9
                        is_selecting = st_idx == 1
                        is_round_eval = st_idx == 2
                        is_shop_state = st_idx == 3
                    else:
                        assert statuses is not None
                        st_name, _, rnd_s, chips, blind_chips, rwon, is_term = statuses[i]
                        prog_now = int(rnd_s)
                        is_selecting = st_name == "SelectingHand"
                        is_round_eval = st_name == "RoundEval"
                        is_shop_state = st_name == "Shop"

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
                                pending_leaves.append((t, obs_buf[i].copy(), o["selection"][i].copy(), cleared, 1.0 if cleared else frac))
                            else:
                                q_val = (1.0 if cleared else 0.0) + 0.01 * (1.0 if cleared else frac)
                                record(t, q_val, cleared, 1.0 if cleared else frac)
                            slot_task[i] = None
                            free_slots.append(i)
                    else:
                        # Symmetric POST_BLIND / POST_BOSS_CASHOUT checkpoint: `prog >= target_prog` and settled into Shop
                        if t.target_prog > 0:
                            prog_hit = prog_now >= t.target_prog
                            if prog_hit and is_round_eval and t.steps_taken < t.max_steps + 4:
                                t.force_cashout = True
                                continue
                            reached_horizon = (prog_hit and is_shop_state) or (prog_now > t.target_prog)
                        else:
                            reached_horizon = t.blinds_gained >= t.shop_horizon_blinds
                            if reached_horizon and is_round_eval and t.steps_taken < t.max_steps + 4:
                                t.force_cashout = True
                                continue
                        hit_limit = t.steps_taken >= t.max_steps
                        if reached_horizon or hit_limit:
                            pending_leaves.append((t, obs_buf[i].copy(), o["selection"][i].copy(), reached_horizon, frac))
                            slot_task[i] = None
                            free_slots.append(i)

                if len(pending_leaves) >= 128:
                    flush_leaves()
            flush_leaves()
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
        *,
        defer_macro_vine: bool = False,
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
        # Prevent infinite back-to-back REORDER_JOKERS loops (permutation composition makes consecutive reorders redundant)
        for i in range(bsz):
            gid_i = int(game_ids[i])
            did_i = int(decision_ids[i])
            if did_i == 0:
                self._active_seq_plan.pop(gid_i, None)
                self._macro_searches_per_game.pop(gid_i, None)
                self._last_macro_search_round.pop(gid_i, None)
            prev = self._last_root_decision.get(gid_i)
            if prev is not None and prev[0] == did_i - 1 and prev[1] == _REORDER_ID and int(mask_np[i].sum()) > 1:
                mask_np[i, _REORDER_ID] = False
        spec_np = np.stack([inf["sel_spec"] for inf in infos], axis=0)
        hctx_np = np.stack([inf["hand_ctx"] for inf in infos], axis=0)

        x_t = torch.cat([torch.from_numpy(raw_np).to(self.device), torch.from_numpy(sel_np).to(self.device)], dim=1)
        mask_t = torch.from_numpy(mask_np).to(self.device)
        spec_t = torch.from_numpy(spec_np).to(self.device).long()
        hctx_t = torch.from_numpy(hctx_np).to(self.device)

        has_folds = getattr(self.model, "critic_folds", None) is not None
        sf_root = torch.tensor([int(g) for g in game_ids], device=self.device, dtype=torch.long) if (has_folds or self.critic_fold_models) else None

        with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
            out_r = (
                self.model(x_t, extra=True, return_folds=True)
                if has_folds
                else self.model(x_t, extra=True)
            )
            logits, val_t, hand_h, glob_h, hand_info, joker_h = out_r[:6]
            fold_lg_r = out_r[6] if (has_folds and len(out_r) > 6) else None
            lp_a, _ = self.model.action_dist(logits, glob_h, mask_t)
            if self.critic_fold_models:
                pwin_t = predict_pwin_tensor(
                    self.model,
                    x_t,
                    amp=use_amp,
                    value_source=self.value_source,
                    critic_is_pwin=self.critic_is_pwin,
                    seed_folds=sf_root,
                    critic_fold_models=self.critic_fold_models,
                    lcb_beta=self.critic_lcb_beta,
                )
            elif has_folds and fold_lg_r is not None and (
                self.value_source == "value" or self.critic_is_pwin or getattr(self.model, "critic_type", "") == "hl_gauss_pwin"
            ):
                v_f_r = self.model.critic_folds.values_from_logits(fold_lg_r)
                pwin_t = self.model.critic_folds.aggregate_lcb(
                    v_f_r, sf_root, lcb_beta=self.critic_lcb_beta
                ).clamp(0.0, 1.0)
            else:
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
            obs_t=x_t,
            amp=use_amp,
        )

        greedy_a_np = greedy_a_t.cpu().numpy()
        g_pk_np = g_pk_t.cpu().numpy()
        g_sp_np = g_sp_t.cpu().numpy()
        g_pm_np = g_pm_t.cpu().numpy()
        probs_np = probs_t.float().cpu().numpy()
        lp_np = lp_a.float().cpu().numpy()
        pwin_np = pwin_t.float().cpu().numpy()

        # Classify games: bypass vs round search vs E3 POST_BLIND shop/skip search vs legacy beam
        st_list = [envs[i].status() for i in range(bsz)]
        sh_decoupled_set: set[int] = set()
        if self.combat_model is not None:
            cm_idx = [i for i, st in enumerate(st_list) if st[0] == "SelectingHand" and not st[6] and not st[5]]
            if cm_idx:
                sh_decoupled_set.update(cm_idx)
                cm_arr = np.asarray(cm_idx, dtype=np.int64)
                cm_t = torch.from_numpy(cm_arr).to(self.device)
                cm_was_tr = self.combat_model.training
                self.combat_model.eval()
                cm_prev_b = getattr(self.combat_model, "len_buckets", 1)
                try:
                    if hasattr(self.combat_model, "len_buckets"):
                        self.combat_model.len_buckets = 1 if len(cm_idx) <= 64 else cm_prev_b
                    cm_a, cm_lp, _, cm_pk, cm_sp, cm_pm = self.combat_model.act(
                        x_t.index_select(0, cm_t),
                        mask_t.index_select(0, cm_t),
                        spec_t.index_select(0, cm_t),
                        hctx_t.index_select(0, cm_t),
                        hctx_np=hctx_np[cm_arr],
                        amp=use_amp,
                        greedy=True,
                    )
                finally:
                    if hasattr(self.combat_model, "len_buckets"):
                        self.combat_model.len_buckets = cm_prev_b
                    if cm_was_tr:
                        self.combat_model.train()
                greedy_a_np[cm_arr] = cm_a.cpu().numpy()
                g_pk_np[cm_arr] = cm_pk.cpu().numpy()
                g_sp_np[cm_arr] = cm_sp.cpu().numpy()
                g_pm_np[cm_arr] = cm_pm.cpu().numpy()
        w_map: dict[int, np.ndarray] = {}
        if self.combat_solver and self.combat_weights:
            sh_idx = [i for i, st in enumerate(st_list) if st[0] == "SelectingHand" and not st[6] and not st[5]]
            if sh_idx:
                idx_sh_t = torch.tensor(sh_idx, device=self.device, dtype=torch.long)
                w_sh = compute_combat_weights_batch(
                    self.model,
                    x_t.index_select(0, idx_sh_t),
                    self.gmap,
                    critic_is_pwin=self.critic_is_pwin,
                    value_source=self.value_source,
                    amp=use_amp,
                    obs_np=raw_np[np.asarray(sh_idx, dtype=np.int64)],
                )
                for row_k, orig_i in enumerate(sh_idx):
                    w_map[orig_i] = w_sh[row_k]

        results: list[SearchResult | None] = [None] * bsz
        search_gi: list[int] = []
        search_modes: list[str] = []
        beam_gi: list[int] = []
        macro_gi: list[int] = []

        proposer_disagrees_map: dict[int, bool] = {}
        if self.macro_vine_search and self.proposer_model is not None:
            prop_check_gi: list[int] = []
            for i in range(bsz):
                st_name, ante_i, rnd_i, _, _, run_won, is_term = st_list[i]
                if (
                    not is_term
                    and not run_won
                    and st_name in ("Shop", "Pack", "BlindSelect")
                    and int(ante_i) <= int(self.macro_search_max_ante)
                    and int(mask_np[i].sum()) > 1
                ):
                    gid_i = int(game_ids[i])
                    rnd_key = (int(rnd_i), str(st_name))
                    if self._last_macro_search_round.get(gid_i) == rnd_key:
                        continue
                    if self.macro_search_max_per_game > 0 and self._macro_searches_per_game.get(gid_i, 0) >= self.macro_search_max_per_game:
                        continue
                    prop_check_gi.append(i)
            if prop_check_gi:
                prev_p_buckets = getattr(self.proposer_model, "len_buckets", 1)
                try:
                    if hasattr(self.proposer_model, "len_buckets"):
                        self.proposer_model.len_buckets = 1 if len(prop_check_gi) <= 64 else prev_p_buckets
                    p_idx = np.asarray(prop_check_gi, dtype=np.int64)
                    p_idx_t = torch.from_numpy(p_idx).to(self.device)
                    xp = x_t.index_select(0, p_idx_t)
                    mp = torch.from_numpy(mask_np[p_idx]).to(self.device)
                    with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                        p_logits, _, _, p_glob_h, _, _ = self.proposer_model(xp, extra=True)
                        p_lp, _ = self.proposer_model.action_dist(p_logits, p_glob_h, mp)
                    p_probs = p_lp.float().exp().cpu().numpy()
                    p_top1 = p_probs.argmax(axis=-1)
                    for k_p, orig_i in enumerate(prop_check_gi):
                        pa = int(p_top1[k_p])
                        pa_p = float(p_probs[k_p, pa])
                        st_p = str(st_list[orig_i][0])
                        proposer_disagrees_map[orig_i] = (
                            (pa != int(greedy_a_np[orig_i]))
                            and (pa != _REORDER_ID)
                            and (st_p == "BlindSelect" or pa_p >= 0.55)
                        )
                finally:
                    if hasattr(self.proposer_model, "len_buckets"):
                        self.proposer_model.len_buckets = prev_p_buckets

        for i in range(bsz):
            st_name, ante_i, _, _, _, run_won, is_term = st_list[i]
            ga = int(greedy_a_np[i])

            # Step 3A: Execute cached deterministic multi-step Shop/Pack suffix if still valid
            gid_seq = int(game_ids[i])
            seq_q = self._active_seq_plan.get(gid_seq)
            if seq_q:
                if (not is_term) and (not run_won) and st_name in ("Shop", "Pack"):
                    plan_a, plan_pks = seq_q.popleft()
                    if not seq_q:
                        self._active_seq_plan.pop(gid_seq, None)
                    if 0 <= plan_a < mask_np.shape[1] and bool(mask_np[i, plan_a]):
                        greedy_pks_s = [int(p) for p in g_pk_np[i] if int(p) >= 0]
                        plan_pks_l = [int(p) for p in plan_pks if int(p) >= 0]
                        p_vec = np.where(mask_np[i], probs_np[i], 0.0).astype(np.float32)
                        s_p = float(p_vec.sum())
                        if s_p > 0.0:
                            p_vec /= s_p
                        pi_imp = (0.15 * p_vec).astype(np.float32)
                        pi_imp[int(plan_a)] += 0.85
                        pi_imp /= max(1e-8, float(pi_imp.sum()))
                        over_s = (int(plan_a) != ga) or (plan_pks_l != greedy_pks_s)
                        if plan_a == ga and plan_pks_l == greedy_pks_s:
                            sp_out, pm_out = g_sp_np[i].copy(), g_pm_np[i].copy()
                        else:
                            sp_out, pm_out = np.zeros((4,), dtype=np.int32), np.zeros((5,), dtype=np.int32)
                        results[i] = SearchResult(
                            action=int(plan_a),
                            picks=plan_pks_l,
                            sel_spec=sp_out,
                            pick_masks=pm_out,
                            pi_improved=pi_imp,
                            q_root=float(pwin_np[i]),
                            v_prior=float(pwin_np[i]),
                            conf=float(probs_np[i, plan_a]),
                            used_search=True,
                            overrode_greedy=over_s,
                            top3_str=_format_top3(probs_np[i], mask_np[i]),
                            note="macro_seq_plan",
                            distill_action=int(plan_a),
                            distill_picks=list(plan_pks_l),
                            distill_sel_spec=sp_out,
                            distill_pick_masks=pm_out,
                        )
                        continue
                else:
                    self._active_seq_plan.pop(gid_seq, None)

            # Full-Combat Oracle bypass applies ONLY when round search is disabled (`search_rounds=False`)
            if self.combat_solver and self.full_combat and (not self.search_rounds) and st_name == "SelectingHand" and not is_term and not run_won:
                greedy_pks = [int(p) for p in g_pk_np[i] if int(p) >= 0]
                sdec = envs[i].solve_combat(ga, greedy_pks, full_combat=True, weights=w_map.get(i))
                if sdec is not None:
                    s_act, s_pks_t, _ = sdec
                    s_pks = [int(p) for p in s_pks_t if int(p) >= 0]
                    overrode = (int(s_act) != ga) or (s_pks != greedy_pks)
                    if overrode:
                        self.combat_solver_overrides += 1
                    p_vec = np.where(mask_np[i], probs_np[i], 0.0).astype(np.float32)
                    s_p = float(p_vec.sum())
                    if s_p > 0.0:
                        p_vec /= s_p
                    results[i] = SearchResult(
                        action=int(s_act),
                        picks=s_pks,
                        sel_spec=g_sp_np[i].copy(),
                        pick_masks=g_pm_np[i].copy(),
                        pi_improved=p_vec,
                        q_root=float(pwin_np[i]),
                        v_prior=float(pwin_np[i]),
                        conf=float(probs_np[i, ga]),
                        used_search=False,
                        overrode_greedy=overrode,
                        top3_str=_format_top3(probs_np[i], mask_np[i]),
                        note="combat_oracle",
                        distill_action=ga,
                        distill_picks=list(greedy_pks),
                        distill_sel_spec=g_sp_np[i].copy(),
                        distill_pick_masks=g_pm_np[i].copy(),
                        solver_controlled=True,
                    )
                    continue

            # Tactical Lethal-Verb Guard: when guaranteed lethal exists and policy picks generic ACT_PLAY
            # or a non-lethal PLAY_* (or non-play on last hand without Hand-1 DNA/Sixth Sense conflict),
            # directly enforce Rust's guaranteed-lethal declared verb & mask and record for distillation.
            if self.lethal_verb_guard and st_name == "SelectingHand" and not is_term and not run_won:
                leth = self._extract_guaranteed_lethal_cand(raw_np[i], mask_np[i], spec_np[i], hctx_np[i])
                if leth is not None:
                    pp_off, pp_r, pp_c = self.gmap["play_preview"]
                    ga_is_lethal_declared = (
                        ga in _PLAY_AID_TO_HT
                        and ga != _PLAY_ID
                        and float(raw_np[i, pp_off + _PLAY_AID_TO_HT[ga] * pp_c + 3]) > 0.5
                    )
                    if not ga_is_lethal_declared:
                        sc_off = self.gmap["scalars"][0]
                        hands_left = float(raw_np[i, sc_off + 13])
                        conflict = self._has_hand1_dna_sixth_conflict(raw_np[i], self.gmap)
                        greedy_pks = [int(p) for p in g_pk_np[i] if int(p) >= 0]
                        # Only override on LAST HAND (`hands_left <= 1`) or accidental generic `ACT_PLAY`.
                        # Never override intentional declared non-lethal `PLAY_*` on hands_left >= 2
                        # (strong policies intentionally play non-lethal hands to farm Green Joker,
                        # Ride the Bus, Vagabond, Wee/Square Joker, Blue Seal, or Gold Cards).
                        chose_generic_play = (ga == _PLAY_ID)
                        if (hands_left <= 1.5 and (ga in _PLAY_ANY_IDS or chose_generic_play) and not conflict) or (
                            chose_generic_play and not (conflict and len(greedy_pks) == 1)
                        ):
                            self.lethal_guard_fixes += 1
                            self.overrides += 1
                            p_vec = np.where(mask_np[i], probs_np[i], 0.0).astype(np.float32)
                            s_p = float(p_vec.sum())
                            if s_p > 0.0:
                                p_vec /= s_p
                            pi_imp = (0.05 * p_vec).astype(np.float32)
                            pi_imp[leth.action] += 0.95
                            pi_imp /= max(1e-8, float(pi_imp.sum()))
                            results[i] = SearchResult(
                                action=int(leth.action),
                                picks=list(leth.picks),
                                sel_spec=np.asarray(leth.sel_spec, dtype=np.int32),
                                pick_masks=np.asarray(leth.pick_masks, dtype=np.int32),
                                pi_improved=pi_imp,
                                q_root=max(float(pwin_np[i]), 0.5),
                                v_prior=float(pwin_np[i]),
                                conf=float(probs_np[i, leth.action]),
                                used_search=True,
                                overrode_greedy=True,
                                cand_count=1,
                                worlds_evaluated=0,
                                top3_str=_format_top3(probs_np[i], mask_np[i]),
                                note=f"lethal_verb_guard({ACTIONS[ga]}->{ACTIONS[leth.action]})",
                                kl_prior=0.0,
                                distill_action=int(leth.action),
                                distill_picks=list(leth.picks),
                                distill_sel_spec=np.asarray(leth.sel_spec, dtype=np.int32),
                                distill_pick_masks=np.asarray(leth.pick_masks, dtype=np.int32),
                            )
                            continue

            eff_conf = float(probs_np[i, ga])
            if (
                ga != _REORDER_ID
                and bool(mask_np[i, _REORDER_ID])
                and not has_utility_reorder_opp(raw_np[i], self.gmap)
            ):
                p_ro = float(probs_np[i, _REORDER_ID])
                if p_ro < 0.95:
                    eff_conf = min(1.0, eff_conf / max(1e-6, 1.0 - p_ro))

            p_row = np.where(mask_np[i], probs_np[i], 0.0)
            p_sum_i = float(p_row.sum())
            ent_i = 0.0
            if p_sum_i > 0.0:
                p_norm = p_row / p_sum_i
                nz = p_norm > 1e-12
                ent_i = float(-np.sum(p_norm[nz] * np.log(p_norm[nz])))

            mode = self._classify_state(
                st_name,
                mask_np[i],
                is_term,
                run_won,
                search_rounds=self.search_rounds,
                search_shops=self.search_shops,
                shop_beam=self.shop_beam,
                shop_beam_round_gate=self.shop_beam_round_gate,
                allow_bs_skip=(self.shop_beam_verify_finalists > 0),
                conf=eff_conf,
                shop_conf_thresh=self.shop_conf_thresh,
                skip_prob=float(probs_np[i, _SKIP_BLIND_ID]) if bool(mask_np[i, _SKIP_BLIND_ID]) else 0.0,
                risk_gate=self.risk_gate,
                obs_row=raw_np[i],
                gmap=self.gmap,
                macro_vine_search=self.macro_vine_search,
                macro_search_max_ante=self.macro_search_max_ante,
                macro_search_ent_thresh=self.macro_search_ent_thresh,
                macro_search_shop_dollars=self.macro_search_shop_dollars,
                macro_early_blind_ante=self.macro_early_blind_ante,
                proposer_disagrees=proposer_disagrees_map.get(i, False),
                ante=int(ante_i),
                ent=ent_i,
            )

            if mode == "macro_vine":
                gid_i = int(game_ids[i])
                rnd_key = (int(st_list[i][2]), str(st_list[i][0]))
                if self._last_macro_search_round.get(gid_i) == rnd_key:
                    mode = None
                elif (
                    self.macro_search_max_per_game > 0
                    and self._macro_searches_per_game.get(gid_i, 0) >= self.macro_search_max_per_game
                ):
                    mode = None
                elif self.playout_cap_p < 1.0 and float(self.rng.random()) >= self.playout_cap_p:
                    mode = None
                    if self.macro_explore_prob > 0.0 and int(mask_np[i].sum()) > 1 and float(self.rng.random()) < self.macro_explore_prob:
                        legal_ex = [int(a) for a in np.flatnonzero(mask_np[i]) if int(a) != ga and int(a) != _REORDER_ID]
                        if legal_ex:
                            if st_name == "BlindSelect" and _SKIP_BLIND_ID in legal_ex:
                                alt_a = _SKIP_BLIND_ID
                            else:
                                p_ex = np.maximum(0.0, probs_np[i, legal_ex].astype(np.float64))
                                if float(p_ex.sum()) > 0.0:
                                    p_ex = 0.5 * (p_ex / float(p_ex.sum())) + 0.5 / len(legal_ex)
                                    alt_a = int(self.rng.choice(legal_ex, p=p_ex))
                                else:
                                    alt_a = int(self.rng.choice(legal_ex))
                            ga = alt_a
                            greedy_a_np[i] = alt_a
                            g_pk_np[i] = -1
                elif defer_macro_vine:
                    results[i] = SearchResult(
                        action=-1,
                        picks=[],
                        sel_spec=np.zeros((4,), dtype=np.int32),
                        pick_masks=np.zeros((5,), dtype=np.int32),
                        pi_improved=np.zeros((1,), dtype=np.float32),
                        q_root=0.0,
                        v_prior=0.0,
                        conf=0.0,
                        used_search=False,
                        overrode_greedy=False,
                        note="__DEFER_MACRO__",
                    )
                    continue
                else:
                    self._last_macro_search_round[gid_i] = rnd_key
                    self._macro_searches_per_game[gid_i] = self._macro_searches_per_game.get(gid_i, 0) + 1

            if mode is None:
                p_vec = np.where(mask_np[i], probs_np[i], 0.0).astype(np.float32)
                s_p = float(p_vec.sum())
                if s_p > 0.0:
                    p_vec /= s_p
                top3 = _format_top3(probs_np[i], mask_np[i])
                pks = [int(p) for p in g_pk_np[i] if int(p) >= 0]
                is_cm = i in sh_decoupled_set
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
                    solver_controlled=is_cm,
                    is_full_search=False,
                )
            elif mode == "macro_vine":
                macro_gi.append(i)
            elif mode == "shop_beam":
                beam_gi.append(i)
            else:
                search_gi.append(i)
                search_modes.append(mode)

        if macro_gi:
            macro_results = self._run_macro_vine_batch(
                envs,
                st_list,
                game_ids,
                decision_ids,
                macro_gi,
                raw_np,
                mask_np,
                spec_np,
                hctx_np,
                probs_np,
                lp_np,
                pwin_np,
                greedy_a_np,
                g_pk_np,
                x_t,
                spec_t,
                hctx_t,
                hand_h,
                glob_h,
                hand_info,
                joker_h,
                use_amp=use_amp,
            )
            for gi, mres in zip(macro_gi, macro_results):
                results[gi] = mres

        if beam_gi:
            beam_results = self._run_shop_beam_batch(
                envs,
                infos,
                game_ids,
                decision_ids,
                beam_gi,
                raw_np,
                mask_np,
                spec_np,
                hctx_np,
                probs_np,
                lp_np,
                pwin_np,
                greedy_a_np,
                g_pk_np,
                g_sp_np,
                g_pm_np,
                x_t,
                spec_t,
                hctx_t,
                hand_h,
                glob_h,
                hand_info,
                joker_h,
                use_amp=use_amp,
            )
            for gi, bres in zip(beam_gi, beam_results):
                results[gi] = bres

        def _apply_bypass_combat_solver() -> None:
            if not self.combat_solver:
                return
            solved_rows: list[tuple[int, int, tuple[int, ...]]] = []
            for i in range(bsz):
                r = results[i]
                if r is None or r.action < 0 or r.solver_controlled or r.used_search:
                    continue
                sdec = envs[i].solve_combat(r.action, r.picks, full_combat=self.full_combat, weights=w_map.get(i))
                if sdec is not None:
                    s_act, s_pks_t, _ = sdec
                    s_pks = tuple(int(p) for p in s_pks_t if int(p) >= 0)
                    if (int(s_act) != r.action) or (list(s_pks) != r.picks):
                        solved_rows.append((i, int(s_act), s_pks))
            if not solved_rows:
                return
            packed = _validate_and_pack_symbolic(self.model, spec_t, hctx_t, hctx_np, solved_rows)
            packed_map = {gi_p: cand_p for gi_p, cand_p in packed}
            pm_arr: np.ndarray | None = None
            has_rust_gate = getattr(self.model, "rust_mask", None) is not None and "play_masks" in self.gmap
            if has_rust_gate:
                m_off, m_r, m_c = self.gmap["play_masks"]
                pm_arr = raw_np[:, m_off : m_off + m_r * m_c].reshape(bsz, m_r, m_c)

            for i, s_act, s_pks in solved_rows:
                r = results[i]
                assert r is not None
                r.action = int(s_act)
                r.picks = list(s_pks)
                r.overrode_greedy = True
                r.solver_controlled = True
                self.combat_solver_overrides += 1

                p_prior = np.where(mask_np[i], probs_np[i], 0.0).astype(np.float32)
                s_p = float(p_prior.sum())
                if s_p > 0.0:
                    p_prior /= s_p
                else:
                    p_prior = mask_np[i].astype(np.float32) / max(1, int(mask_np[i].sum()))
                pi_imp = (0.15 * p_prior).astype(np.float32)
                if 0 <= s_act < pi_imp.shape[0] and bool(mask_np[i, s_act]):
                    pi_imp[int(s_act)] += 0.85
                    pi_imp /= max(1e-8, float(pi_imp.sum()))
                    r.pi_improved = pi_imp

                cand = packed_map.get(i)
                if cand is not None:
                    pms = cand.pick_masks
                    ht_idx = _PLAY_AID_TO_HT.get(int(s_act), -1)
                    if has_rust_gate and pm_arr is not None and ht_idx >= 0 and pm_arr[i, ht_idx].any():
                        forced = {h for h in range(24) if ((int(hctx_np[i, h]) >> 9) & 1) != 0}
                        rust_pks = tuple(h for h in range(24) if pm_arr[i, ht_idx, h] > 0.5 and h not in forced)
                        if tuple(sorted(cand.picks)) == rust_pks and (int(pms[0]) & HS.RUST_MASK_BIT) == 0:
                            pms = (int(pms[0]) | HS.RUST_MASK_BIT, *pms[1:])
                    r.distill_action = int(cand.action)
                    r.distill_picks = list(cand.picks)
                    r.distill_sel_spec = np.asarray(cand.sel_spec, dtype=np.int32)
                    r.distill_pick_masks = np.asarray(pms, dtype=np.int32)
                else:
                    r.distill_action = int(s_act)
                    r.distill_picks = list(s_pks)

        if not search_gi:
            _apply_bypass_combat_solver()
            for i, r in enumerate(results):
                if r is not None and r.action >= 0:
                    self._last_root_decision[int(game_ids[i])] = (int(decision_ids[i]), int(r.action))
            if was_training:
                self.model.train()
            return [r for r in results if r is not None]

        # 1b. Pre-candidate unanimous-clear risk gate on `round` states (avoids candidate decoding on ~85% of combat steps)
        gate_stats: dict[int, list[tuple[float, bool, float]]] = {}
        gate_w = min(self.max_final_worlds, max(4, min(6, self.min_worlds * 2)))
        if self.risk_gate and search_gi:
            round_slots = [k for k, m in enumerate(search_modes) if m == "round"]
            if round_slots:
                gate_tasks: list[_RolloutTask] = []
                src_envs_gate = [envs[gi] for gi in search_gi]
                for k in round_slots:
                    gi = search_gi[k]
                    ga_g = int(greedy_a_np[gi])
                    gp_g = tuple(int(p) for p in g_pk_np[gi] if int(p) >= 0)
                    for w in range(gate_w):
                        ws = _world_seed(game_ids[gi], decision_ids[gi], w, 0)
                        gate_tasks.append(
                            _RolloutTask(
                                game_slot=k,
                                cand_idx=0,
                                action=ga_g,
                                picks=gp_g,
                                world_idx=w,
                                world_seed=ws,
                                mode="round",
                                max_steps=self.round_max_steps,
                                shop_horizon_blinds=self.shop_horizon_blinds,
                                game_id=int(game_ids[gi]),
                            )
                        )
                gres = self._run_rollout_tasks(gate_tasks, src_envs_gate)
                passed_ks: set[int] = set()
                for k in round_slots:
                    gi = search_gi[k]
                    vals = gres.get((k, 0), [])
                    if vals and all(cl for _, cl, _ in vals):
                        passed_ks.add(k)
                        self.total_searches += 1
                        self.round_searches += 1
                        self.gate_skips += 1
                        ga = int(greedy_a_np[gi])
                        pks = [int(p) for p in g_pk_np[gi] if int(p) >= 0]
                        p_vec = np.where(mask_np[gi], probs_np[gi], 0.0).astype(np.float32)
                        s_p = float(p_vec.sum())
                        if s_p > 0.0:
                            p_vec /= s_p
                        mean_q = float(sum(qv for qv, _, _ in vals) / len(vals))
                        results[gi] = SearchResult(
                            action=ga,
                            picks=pks,
                            sel_spec=g_sp_np[gi].copy(),
                            pick_masks=g_pm_np[gi].copy(),
                            pi_improved=p_vec,
                            q_root=mean_q,
                            v_prior=float(pwin_np[gi]),
                            conf=float(probs_np[gi, ga]),
                            used_search=True,
                            overrode_greedy=False,
                            cand_count=1,
                            worlds_evaluated=len(vals),
                            top3_str=_format_top3(probs_np[gi], mask_np[gi]),
                            note=f"round q={mean_q:.3f} (v={pwin_np[gi]:.3f}, sims={len(vals)})",
                            kl_prior=0.0,
                            distill_action=ga,
                            distill_picks=list(pks),
                            distill_sel_spec=g_sp_np[gi].copy(),
                            distill_pick_masks=g_pm_np[gi].copy(),
                        )
                    elif vals:
                        gate_stats[gi] = vals
                if passed_ks:
                    keep = [(gi, m) for k, (gi, m) in enumerate(zip(search_gi, search_modes)) if k not in passed_ks]
                    search_gi = [x[0] for x in keep]
                    search_modes = [x[1] for x in keep]

        if not search_gi:
            _apply_bypass_combat_solver()
            for i, r in enumerate(results):
                if r is not None:
                    self._last_root_decision[int(game_ids[i])] = (int(decision_ids[i]), int(r.action))
            if was_training:
                self.model.train()
            return [r for r in results if r is not None]

        # 2. Extract macro-action candidates per searching game (injecting solver decisions as competing arms)
        extra_proposals_s: list[list[tuple[int, tuple[int, ...]]]] = [[] for _ in search_gi]
        if self.combat_solver:
            for k_s, gi_s in enumerate(search_gi):
                ga_s = int(greedy_a_np[gi_s])
                gp_s = [int(p) for p in g_pk_np[gi_s] if int(p) >= 0]
                modes_to_try = (False, True) if search_modes[k_s] == "round" else (False,)
                seen_ep: set[tuple[int, tuple[int, ...]]] = set()
                for fc_flag in modes_to_try:
                    sdec = envs[gi_s].solve_combat(ga_s, gp_s, full_combat=fc_flag, weights=w_map.get(gi_s))
                    if sdec is not None:
                        s_act, s_pks_t, _ = sdec
                        s_pks = tuple(int(p) for p in s_pks_t if int(p) >= 0)
                        key = (int(s_act), s_pks)
                        if key not in seen_ep:
                            seen_ep.add(key)
                            extra_proposals_s[k_s].append(key)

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
            extra_proposals=extra_proposals_s,
            amp=use_amp,
            pick_fn=self.net.pick_roll,
            use_gumbel_noise=self.use_gumbel_noise,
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

        # Compute root blind-progress metadata cleanly for exact POST_BLIND / matching boundary rollout horizons
        root_meta: list[tuple[bool, int, int]] = []
        bt_off_g = self.gmap["blind_tags"][0] if "blind_tags" in self.gmap else -1
        for k in range(n_s):
            gi = search_gi[k]
            if self._sc_off is not None:
                st_0, prog_0, on_deck_0, _ = _blind_progress(raw_np[gi], self._sc_off)
            else:
                st_0 = 3 if st_list[gi][0] in ("Shop", "Pack") else 0
                prog_0 = int(st_list[gi][2])
                on_deck_0 = 1
            root_in_shop = st_0 in (3, 4, 5, 6, 7, 8)
            if root_in_shop:
                tgt_p = prog_0 + self.shop_horizon_blinds
            else:
                rem_boss = max(1, 4 - max(1, min(3, on_deck_0)))
                if on_deck_0 == 1 and bt_off_g >= 0 and not has_utility_reorder_opp(raw_np[gi], self.gmap):
                    tag_id = int(round(float(raw_np[gi, bt_off_g])))
                    tgt_p = prog_0 + rem_boss if (tag_id in _BOSS_DELAYED_TAG_IDS) else prog_0 + 2
                else:
                    tgt_p = prog_0 + rem_boss
            root_meta.append((root_in_shop, prog_0, tgt_p))

        # Seed candidate 0 statistics from pre-candidate risk gate for remaining `round` games
        for k in range(n_s):
            gi = search_gi[k]
            if search_modes[k] == "round" and gi in gate_stats:
                vals = gate_stats[gi]
                for qv, cl, _ in vals:
                    q_sums[k][0] += qv
                    q_cnts[k][0] += 1
                    clear_cnts[k][0] += 1 if cl else 0
                world_cursor[k] = gate_w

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
                root_in_shop, prog_0, tgt_p = root_meta[k]
                if mode == "round":
                    max_st = self.round_max_steps
                elif root_in_shop:
                    max_st = min(self.shop_max_steps, 45 * self.shop_horizon_blinds + 15)
                else:
                    max_st = self.shop_max_steps
                # Shared CRN world seeds for this stage across all surviving candidates of game k
                w_seeds = [
                    _world_seed(game_ids[gi], decision_ids[gi], world_cursor[k] + wi, st_idx + 1)
                    for wi in range(delta_w)
                ]
                for ci in surviving[k]:
                    cand = cands_batch[k][ci]
                    forbid_skip = bool(mode == "shop" and (root_in_shop or cand.action != _SKIP_BLIND_ID))
                    shop_s0 = 1 if (root_in_shop and cand.action not in (_END_SHOP_ID, _SKIP_PACK_ID)) else 0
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
                                prog_0=prog_0,
                                target_prog=tgt_p if mode == "shop" else 0,
                                forbid_first_skip=forbid_skip,
                                root_in_shop=root_in_shop,
                                shop_steps=shop_s0,
                                game_id=int(game_ids[gi]),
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

                overrode = (chosen.action != greedy_a) or (list(chosen.picks) != greedy_pks)
                if chosen.action != greedy_a:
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

        _apply_bypass_combat_solver()
        for i, r in enumerate(results):
            if r is not None:
                self._last_root_decision[int(game_ids[i])] = (int(decision_ids[i]), int(r.action))
        if was_training:
            self.model.train()
        return [r for r in results if r is not None]

    @staticmethod
    def _select_shop_beam_actions(
        mask_1d: np.ndarray,
        lp_1d: np.ndarray,
        obs_row: np.ndarray,
        gmap: dict[str, tuple[int, int, int]],
        *,
        beam_width: int,
        greedy_a: int | None = None,
        is_root: bool = True,
    ) -> list[int]:
        """Selects macro-actions for intra-shop beam expansion, guaranteeing Sell->Buy & EndShop coverage."""
        legal = np.flatnonzero(mask_1d)
        if len(legal) == 0:
            return []
        selected: list[int] = []
        seen: set[int] = set()

        def add(aid: int) -> None:
            if aid >= 0 and aid not in seen and bool(mask_1d[aid]):
                seen.add(aid)
                selected.append(int(aid))

        if greedy_a is not None:
            add(int(greedy_a))

        order = legal[np.argsort(-lp_1d[legal])]
        cap = beam_width if is_root else max(3, min(4, beam_width))
        for aid_np in order:
            aid = int(aid_np)
            add(aid)
            if len(selected) >= cap:
                break

        # Always compare against baseline shop exit (`END_SHOP`), Reroll, and BlindSelect (`SELECT`/`SKIP`).
        if bool(mask_1d[_END_SHOP_ID]):
            add(_END_SHOP_ID)
            if is_root and bool(mask_1d[_REROLL_ID]):
                add(_REROLL_ID)
            if not is_root:
                # At depth >= 1 (e.g. right after Sell), explicitly include top legal BUY_0..7 by shop_preview gain
                legal_buys = [aid for aid in _BUY_IDS if bool(mask_1d[aid])]
                if legal_buys:
                    sp_pv_off = gmap["shop_preview"][0] if "shop_preview" in gmap else -1
                    legal_buys.sort(
                        key=lambda aid: (
                            float(obs_row[sp_pv_off + (aid - _BUY_IDS[0]) * 4]) if sp_pv_off >= 0 else 0.0,
                            float(lp_1d[aid]),
                        ),
                        reverse=True,
                    )
                    for aid in legal_buys[:2]:
                        add(aid)
        if bool(mask_1d[_SKIP_PACK_ID]):
            add(_SKIP_PACK_ID)
        if bool(mask_1d[_SELECT_BLIND_ID]):
            add(_SELECT_BLIND_ID)
        if bool(mask_1d[_SKIP_BLIND_ID]):
            add(_SKIP_BLIND_ID)

        # Include legal SELL_JOKER candidates at root without artificial slot/dollar gating
        if is_root and bool(mask_1d[_END_SHOP_ID]):
            legal_sells = [aid for aid in _SELL_JOKER_IDS if bool(mask_1d[aid])]
            if legal_sells:
                jp_off = gmap["joker_preview"][0] if "joker_preview" in gmap else -1

                def _sell_key(aid: int) -> tuple[float, float]:
                    slot = aid - _SELL_JOKER_IDS[0]
                    g_val = float(obs_row[jp_off + slot * 4]) if jp_off >= 0 else 0.0
                    return (g_val, float(lp_1d[aid]))

                legal_sells.sort(key=_sell_key, reverse=True)
                for aid in legal_sells[:2]:
                    add(aid)

        return selected

    @torch.no_grad()
    def _run_shop_beam_batch(
        self,
        envs: Sequence[BalatroEnv],
        infos: Sequence[dict[str, Any]],
        game_ids: Sequence[int],
        decision_ids: Sequence[int],
        beam_gi: list[int],
        raw_np: np.ndarray,
        mask_np: np.ndarray,
        spec_np: np.ndarray,
        hctx_np: np.ndarray,
        probs_np: np.ndarray,
        lp_np: np.ndarray,
        pwin_np: np.ndarray,
        greedy_a_np: np.ndarray,
        g_pk_np: np.ndarray,
        g_sp_np: np.ndarray,
        g_pm_np: np.ndarray,
        x_t: torch.Tensor,
        spec_t: torch.Tensor,
        hctx_t: torch.Tensor,
        hand_h: torch.Tensor,
        glob_h: torch.Tensor,
        hand_info: tuple[torch.Tensor, ...],
        joker_h: torch.Tensor,
        *,
        use_amp: bool,
    ) -> list[SearchResult]:
        """Selective depth 2-3 intra-shop beam search with strict W-world zero-peeking on stochastic actions."""
        n_b = len(beam_gi)
        owned_envs: list[BalatroEnv] = []
        prev_buckets = getattr(self.model, "len_buckets", 1)

        try:
            # 1. Build root macro candidates for every beam-searching game in one batched pick-decode pass
            root_cands: list[list[MacroCandidate]] = [[] for _ in range(n_b)]
            dec_rows: list[int] = []
            dec_aids: list[int] = []
            dec_meta: list[tuple[int, int]] = []  # (k, aid)

            for k, gi in enumerate(beam_gi):
                self.total_searches += 1
                self.shop_searches += 1
                self.shop_beam_searches += 1
                ga = int(greedy_a_np[gi])
                aids = self._select_shop_beam_actions(
                    mask_np[gi],
                    lp_np[gi],
                    raw_np[gi],
                    self.gmap,
                    beam_width=self.shop_beam_width,
                    greedy_a=ga,
                    is_root=True,
                )
                for aid in aids:
                    dec_rows.append(gi)
                    dec_aids.append(aid)
                    dec_meta.append((k, aid))

            if dec_rows:
                r_idx = torch.tensor(dec_rows, device=self.device, dtype=torch.long)
                a_dec = torch.tensor(dec_aids, device=self.device, dtype=torch.long)
                pk_d, sp_d, pm_d = decode_greedy_picks_batch(
                    self.model,
                    a_dec,
                    spec_t.index_select(0, r_idx),
                    hctx_t.index_select(0, r_idx),
                    hctx_np[np.asarray(dec_rows, dtype=np.int64)],
                    hand_h.index_select(0, r_idx),
                    glob_h.index_select(0, r_idx),
                    tuple(t.index_select(0, r_idx) for t in hand_info),
                    joker_h.index_select(0, r_idx),
                    obs_t=x_t.index_select(0, r_idx),
                    amp=use_amp,
                )
                pk_d_np = pk_d.cpu().numpy()
                sp_d_np = sp_d.cpu().numpy()
                pm_d_np = pm_d.cpu().numpy()
                for row_i, (k, aid) in enumerate(dec_meta):
                    gi = beam_gi[k]
                    pks = tuple(int(p) for p in pk_d_np[row_i] if int(p) >= 0)
                    root_cands[k].append(
                        MacroCandidate(
                            action=aid,
                            picks=pks,
                            sel_spec=tuple(int(x) for x in sp_d_np[row_i]),
                            pick_masks=tuple(int(x) for x in pm_d_np[row_i]),
                        )
                    )

            best_q: list[list[float]] = [[-1e9] * len(root_cands[k]) for k in range(n_b)]
            eval_counts: list[list[int]] = [[0] * len(root_cands[k]) for k in range(n_b)]

            # Beam frontier entries: (k, root_ci, env, obs_row, mask_row, lp_row, reorder_pen, action_tuple_list)
            # At depth 0, frontier expands root_cands directly.
            frontier: list[tuple[int, int, BalatroEnv, float, list[tuple[int, tuple[int, ...]]]]] = []
            for k, gi in enumerate(beam_gi):
                for ci, cand in enumerate(root_cands[k]):
                    frontier.append((k, ci, envs[gi], 0.0, [(cand.action, cand.picks)]))

            for depth in range(self.shop_beam_depth):
                if not frontier:
                    break

                # Expand every (parent_env, action, picks) in frontier
                # Stochastic actions expand across `W = shop_beam_worlds` re-randomized unseen-RNG worlds!
                group_vals: list[list[float]] = []
                group_meta: list[tuple[int, int, float, bool]] = []  # (k, root_ci, reorder_pen, is_stoch)
                eval_envs: list[BalatroEnv] = []
                eval_gids: list[int] = []  # index into group_vals
                eval_settle_mode: list[str] = []  # "", "pack", "reroll"
                eval_is_det_expandable: list[bool] = []
                eval_det_meta: list[tuple[int, int, float]] = []

                for k, root_ci, p_env, r_pen, acts_to_try in frontier:
                    gi = beam_gi[k]
                    for aid, picks in acts_to_try:
                        is_stoch = aid in _STOCHASTIC_SHOP_ACTIONS
                        n_w = self.shop_beam_worlds if is_stoch else 1
                        new_pen = r_pen + (1e-4 if aid == _REORDER_ID else 0.0)
                        g_id = len(group_vals)
                        group_vals.append([])
                        group_meta.append((k, root_ci, new_pen, is_stoch))
                        for w in range(n_w):
                            ws = _world_seed(game_ids[gi], decision_ids[gi], w, depth + 1) if is_stoch else None
                            c_env = p_env.clone_env(resample_seed=ws)
                            owned_envs.append(c_env)
                            _, _, term, trunc, c_inf = c_env.step((aid, list(picks)))
                            self.shop_beam_nodes += 1
                            if term or trunc:
                                group_vals[g_id].append(1.0 if bool(c_inf.get("won", False)) else 0.0)
                                continue
                            st_c, _, _, _, _, rwon_c, is_term_c = c_env.status()
                            if rwon_c:
                                group_vals[g_id].append(1.0)
                                continue
                            if is_term_c:
                                group_vals[g_id].append(0.0)
                                continue
                            settle_m = ""
                            if is_stoch:
                                if st_c == "Pack":
                                    settle_m = "pack"
                                elif aid == _REROLL_ID and st_c == "Shop":
                                    settle_m = "reroll"
                            det_exp = (
                                (not is_stoch)
                                and (depth + 1 < self.shop_beam_depth)
                                and (st_c in ("Shop", "Pack"))
                                and (aid not in (_END_SHOP_ID, _SKIP_PACK_ID))
                                and (int(c_env.action_masks().sum()) > 1)
                            )
                            eval_envs.append(c_env)
                            eval_gids.append(g_id)
                            eval_settle_mode.append(settle_m)
                            eval_is_det_expandable.append(det_exp)
                            eval_det_meta.append((k, root_ci, new_pen))

                # Fast batched greedy settle for stochastic Pack / Reroll children (max 2 steps)
                for settle_step in range(2):
                    s_idxs = [
                        idx
                        for idx, sm in enumerate(eval_settle_mode)
                        if (sm == "pack" and eval_envs[idx].status()[0] == "Pack")
                        or (sm == "reroll" and settle_step == 0 and eval_envs[idx].status()[0] == "Shop")
                    ]
                    if not s_idxs:
                        break
                    if hasattr(self.model, "len_buckets"):
                        self.model.len_buckets = 1 if len(s_idxs) <= 64 else prev_buckets
                    s_raw = np.stack([eval_envs[i].obs_buffer for i in s_idxs], axis=0)
                    s_sel = np.stack([eval_envs[i]._selbuf for i in s_idxs], axis=0)
                    s_mask = np.stack([eval_envs[i].action_masks() for i in s_idxs], axis=0)
                    s_spec = np.stack([eval_envs[i].sel_specs() for i in s_idxs], axis=0)
                    s_hctx = np.stack([eval_envs[i].hand_ctx() for i in s_idxs], axis=0)
                    sx_t = torch.cat([torch.from_numpy(s_raw).to(self.device), torch.from_numpy(s_sel).to(self.device)], dim=1)
                    sa_t, _, _, spk_t, _, _ = self.model.act(
                        sx_t,
                        torch.from_numpy(s_mask).to(self.device),
                        torch.from_numpy(s_spec).to(self.device).long(),
                        torch.from_numpy(s_hctx).to(self.device),
                        s_hctx,
                        amp=use_amp,
                        pick_fn=self.net.pick_roll,
                        greedy=True,
                    )
                    s_apk = torch.cat([sa_t[:, None], spk_t], dim=1).cpu().numpy()
                    for loc_i, idx in enumerate(s_idxs):
                        aid_s = int(s_apk[loc_i, 0])
                        pks_s = [int(p) for p in s_apk[loc_i, 1:] if int(p) >= 0]
                        _, _, term_s, trunc_s, inf_s = eval_envs[idx].step((aid_s, pks_s))
                        if term_s or trunc_s:
                            group_vals[eval_gids[idx]].append(1.0 if bool(inf_s.get("won", False)) else 0.0)
                            eval_settle_mode[idx] = "done"

                # Single batched GPU forward pass over all surviving non-terminal children
                alive_idxs = [i for i, sm in enumerate(eval_settle_mode) if sm != "done"]
                need_next_expand = (depth + 1 < self.shop_beam_depth) and any(
                    eval_is_det_expandable[i] for i in alive_idxs
                )
                child_scores: dict[int, float] = {}
                next_candidates_by_game: list[list[tuple[float, int, int, float, BalatroEnv, np.ndarray, np.ndarray]]] = [
                    [] for _ in range(n_b)
                ]

                if alive_idxs:
                    self.total_leaf_evals += len(alive_idxs)
                    if hasattr(self.model, "len_buckets"):
                        self.model.len_buckets = 1 if len(alive_idxs) <= 64 else prev_buckets
                    c_raw = np.stack([eval_envs[i].obs_buffer for i in alive_idxs], axis=0)
                    c_sel = np.stack([eval_envs[i]._selbuf for i in alive_idxs], axis=0)
                    cx_t = torch.cat(
                        [torch.from_numpy(c_raw).to(self.device), torch.from_numpy(c_sel).to(self.device)],
                        dim=1,
                    )
                    sf_alive = None
                    if getattr(self.model, "critic_folds", None) is not None or self.critic_fold_models:
                        sf_alive = torch.tensor(
                            [int(game_ids[beam_gi[eval_det_meta[idx][0]]]) for idx in alive_idxs],
                            device=self.device,
                            dtype=torch.long,
                        )
                    if need_next_expand:
                        c_mask = np.stack([eval_envs[i].action_masks() for i in alive_idxs], axis=0)
                        cmask_t = torch.from_numpy(c_mask).to(self.device)
                        with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                            c_logits, c_val_t, c_hand_h, c_glob_h, c_hand_info, c_joker_h = self.model(cx_t, extra=True)
                            c_lp_a, _ = self.model.action_dist(c_logits, c_glob_h, cmask_t)
                            if sf_alive is not None:
                                c_pwin_t = predict_pwin_from_obs(
                                    self.model,
                                    cx_t,
                                    amp=use_amp,
                                    value_source=self.value_source,
                                    critic_is_pwin=self.critic_is_pwin,
                                    seed_folds=sf_alive,
                                    critic_fold_models=self.critic_fold_models,
                                    lcb_beta=self.critic_lcb_beta,
                                )
                            else:
                                c_pwin_t = extract_pwin(
                                    self.model,
                                    c_glob_h[:, 0],
                                    c_val_t,
                                    value_source=self.value_source,
                                    critic_is_pwin=self.critic_is_pwin,
                                )
                        c_pwin_np = c_pwin_t.float().cpu().numpy()
                        c_lp_np = c_lp_a.float().cpu().numpy()
                    else:
                        c_pwin_np = predict_pwin_from_obs(
                            self.model,
                            cx_t,
                            amp=use_amp,
                            value_source=self.value_source,
                            critic_is_pwin=self.critic_is_pwin,
                            seed_folds=sf_alive,
                            critic_fold_models=self.critic_fold_models,
                            lcb_beta=self.critic_lcb_beta,
                        ).float().cpu().numpy()
                        c_mask = None
                        c_lp_np = None

                    for loc_i, idx in enumerate(alive_idxs):
                        pv = float(c_pwin_np[loc_i])
                        group_vals[eval_gids[idx]].append(pv)
                        child_scores[idx] = pv
                        if need_next_expand and eval_is_det_expandable[idx]:
                            k_c, rci_c, rpen_c = eval_det_meta[idx]
                            assert c_mask is not None and c_lp_np is not None
                            next_candidates_by_game[k_c].append(
                                (pv - rpen_c, loc_i, rci_c, rpen_c, eval_envs[idx], c_mask[loc_i], c_lp_np[loc_i])
                            )

                # Aggregate each group (mean across W worlds for stochastic, exact single val for deterministic)
                for g_id, vals in enumerate(group_vals):
                    if not vals:
                        continue
                    k_g, rci_g, rpen_g, _ = group_meta[g_id]
                    g_mean = float(sum(vals) / len(vals)) - rpen_g
                    eval_counts[k_g][rci_g] += len(vals)
                    if g_mean > best_q[k_g][rci_g]:
                        best_q[k_g][rci_g] = g_mean

                # Prune to top `shop_beam_width` deterministic nodes per game and decode their depth+1 picks
                next_frontier: list[tuple[int, int, BalatroEnv, float, list[tuple[int, tuple[int, ...]]]]] = []
                if need_next_expand and alive_idxs:
                    sub_dec_loc: list[int] = []
                    sub_dec_aids: list[int] = []
                    sub_node_specs: list[tuple[int, int, BalatroEnv, float, int, int]] = []
                    # (k, root_ci, env, rpen, start_idx_in_dec, count)
                    for k_c in range(n_b):
                        cands_k = next_candidates_by_game[k_c]
                        if not cands_k:
                            continue
                        cands_k.sort(key=lambda t: t[0], reverse=True)
                        # Keep top beam_width nodes
                        kept = cands_k[: self.shop_beam_width]
                        for _, loc_i, rci_c, rpen_c, env_c, m_row, lp_row in kept:
                            aids_next = self._select_shop_beam_actions(
                                m_row,
                                lp_row,
                                env_c.obs_buffer,
                                self.gmap,
                                beam_width=self.shop_beam_width,
                                greedy_a=None,
                                is_root=False,
                            )
                            if not aids_next:
                                continue
                            s0 = len(sub_dec_loc)
                            for aid_n in aids_next:
                                sub_dec_loc.append(loc_i)
                                sub_dec_aids.append(aid_n)
                            sub_node_specs.append((k_c, rci_c, env_c, rpen_c, s0, len(aids_next)))

                    if sub_dec_loc:
                        c_spec = np.stack([eval_envs[i].sel_specs() for i in alive_idxs], axis=0)
                        c_hctx = np.stack([eval_envs[i].hand_ctx() for i in alive_idxs], axis=0)
                        loc_t = torch.tensor(sub_dec_loc, device=self.device, dtype=torch.long)
                        aid_t = torch.tensor(sub_dec_aids, device=self.device, dtype=torch.long)
                        c_spec_t = torch.from_numpy(c_spec).to(self.device).long()
                        c_hctx_t = torch.from_numpy(c_hctx).to(self.device)
                        spk2, _, _ = decode_greedy_picks_batch(
                            self.model,
                            aid_t,
                            c_spec_t.index_select(0, loc_t),
                            c_hctx_t.index_select(0, loc_t),
                            c_hctx[np.asarray(sub_dec_loc, dtype=np.int64)],
                            c_hand_h.index_select(0, loc_t),
                            c_glob_h.index_select(0, loc_t),
                            tuple(t.index_select(0, loc_t) for t in c_hand_info),
                            c_joker_h.index_select(0, loc_t),
                            obs_t=cx_t.index_select(0, loc_t),
                            amp=use_amp,
                        )
                        spk2_np = spk2.cpu().numpy()
                        for k_c, rci_c, env_c, rpen_c, s0, cnt in sub_node_specs:
                            acts_p = [
                                (
                                    sub_dec_aids[s0 + j],
                                    tuple(int(p) for p in spk2_np[s0 + j] if int(p) >= 0),
                                )
                                for j in range(cnt)
                            ]
                            next_frontier.append((k_c, rci_c, env_c, rpen_c, acts_p))
                frontier = next_frontier

            # 2. Stage 2 — Selective Finalist Confirmation Gate (6-world 1-2 blind determinized rollouts
            #    triggered ONLY when Stage 1 proposes an override OR BlindSelect has a strong skip tag,
            #    preventing V(s) Goodharting without injecting 3-world rollout noise into every shop).
            verified_q: list[dict[int, float]] = [{} for _ in range(n_b)]
            if self.shop_beam_verify_finalists > 0:
                verify_tasks: list[_RolloutTask] = []
                beam_src_envs = [envs[gi] for gi in beam_gi]
                for k, gi in enumerate(beam_gi):
                    cands = root_cands[k]
                    if len(cands) < 2:
                        continue
                    s1_q = [best_q[k][ci] if best_q[k][ci] > -1e8 else float(pwin_np[gi]) for ci in range(len(cands))]
                    greedy_a = int(greedy_a_np[gi])
                    greedy_ci_opt = next((ci for ci, c in enumerate(cands) if c.action == greedy_a), None)
                    greedy_ci = greedy_ci_opt if greedy_ci_opt is not None else 0
                    is_bs_skip = bool(mask_np[gi, _SELECT_BLIND_ID] and mask_np[gi, _SKIP_BLIND_ID])
                    ranked = sorted(
                        range(len(cands)),
                        key=lambda ci: s1_q[ci] + 0.06 * float(lp_np[gi, cands[ci].action]),
                        reverse=True,
                    )
                    best_s1_ci = ranked[0]
                    should_verify = is_bs_skip or (greedy_ci_opt is not None and best_s1_ci != greedy_ci)
                    if not should_verify:
                        continue
                    finalists: list[int] = [greedy_ci]
                    for ci in ranked:
                        if ci not in finalists:
                            finalists.append(ci)
                        if len(finalists) >= max(2, self.shop_beam_verify_finalists):
                            break
                    if is_bs_skip:
                        skip_ci = next((ci for ci, c in enumerate(cands) if c.action == _SKIP_BLIND_ID), None)
                        if skip_ci is not None and skip_ci not in finalists:
                            finalists.append(skip_ci)
                    self.shop_beam_verifications += 1
                    st_b0, prog_b0, on_deck_b0, _ = _blind_progress(raw_np[gi], self._sc_off)
                    root_in_shop_b = st_b0 in (3, 4, 5, 6, 7, 8)
                    bt_off_b = self.gmap["blind_tags"][0] if "blind_tags" in self.gmap else -1
                    if root_in_shop_b:
                        tgt_prog_b = prog_b0 + self.shop_beam_verify_blinds
                    else:
                        rem_boss_b = max(1, 4 - max(1, min(3, on_deck_b0)))
                        if on_deck_b0 == 1 and bt_off_b >= 0 and not has_utility_reorder_opp(raw_np[gi], self.gmap):
                            tag_id_b = int(round(float(raw_np[gi, bt_off_b])))
                            tgt_prog_b = prog_b0 + rem_boss_b if (tag_id_b in _BOSS_DELAYED_TAG_IDS) else prog_b0 + 2
                        else:
                            tgt_prog_b = prog_b0 + rem_boss_b
                    max_st_b = 110 if is_bs_skip else min(self.shop_max_steps, 45 * self.shop_beam_verify_blinds + 15)
                    for ci in finalists:
                        cand = cands[ci]
                        forbid_skip_b = bool(root_in_shop_b or cand.action != _SKIP_BLIND_ID)
                        shop_s0_b = 1 if (root_in_shop_b and cand.action not in (_END_SHOP_ID, _SKIP_PACK_ID)) else 0
                        for w in range(self.shop_beam_verify_worlds):
                            ws = _world_seed(game_ids[gi], decision_ids[gi], w, 991)
                            verify_tasks.append(
                                _RolloutTask(
                                    game_slot=k,
                                    cand_idx=ci,
                                    action=cand.action,
                                    picks=cand.picks,
                                    world_idx=w,
                                    world_seed=ws,
                                    mode="shop",
                                    max_steps=max_st_b,
                                    shop_horizon_blinds=self.shop_beam_verify_blinds,
                                    prog_0=prog_b0,
                                    target_prog=tgt_prog_b,
                                    forbid_first_skip=forbid_skip_b,
                                    root_in_shop=root_in_shop_b,
                                    shop_steps=shop_s0_b,
                                    game_id=int(game_ids[gi]),
                                )
                            )
                if verify_tasks:
                    vres = self._run_rollout_tasks(verify_tasks, beam_src_envs)
                    for (k_v, ci_v), vals in vres.items():
                        if vals:
                            verified_q[k_v][ci_v] = float(sum(qv for qv, _, _ in vals) / len(vals))
                            eval_counts[k_v][ci_v] += len(vals)

            # 3. Build SearchResults for all beam-searched games
            out_results: list[SearchResult] = []
            for k, gi in enumerate(beam_gi):
                cands = root_cands[k]
                greedy_a = int(greedy_a_np[gi])
                greedy_pks = [int(p) for p in g_pk_np[gi] if int(p) >= 0]
                if not cands:
                    p_vec = np.where(mask_np[gi], probs_np[gi], 0.0).astype(np.float32)
                    s_p = float(p_vec.sum())
                    if s_p > 0.0:
                        p_vec /= s_p
                    out_results.append(
                        SearchResult(
                            action=greedy_a,
                            picks=greedy_pks,
                            sel_spec=g_sp_np[gi].copy(),
                            pick_masks=g_pm_np[gi].copy(),
                            pi_improved=p_vec,
                            q_root=float(pwin_np[gi]),
                            v_prior=float(pwin_np[gi]),
                            conf=float(probs_np[gi, greedy_a]),
                            used_search=False,
                            overrode_greedy=False,
                            top3_str=_format_top3(probs_np[gi], mask_np[gi]),
                            distill_action=greedy_a,
                            distill_picks=list(greedy_pks),
                            distill_sel_spec=g_sp_np[gi].copy(),
                            distill_pick_masks=g_pm_np[gi].copy(),
                        )
                    )
                    continue

                is_bs_skip = bool(mask_np[gi, _SELECT_BLIND_ID] and mask_np[gi, _SKIP_BLIND_ID])
                cand_q = []
                for ci in range(len(cands)):
                    q1 = best_q[k][ci] if best_q[k][ci] > -1e8 else float(pwin_np[gi])
                    if ci in verified_q[k]:
                        q_blend = 0.65 * verified_q[k][ci] + 0.35 * q1
                    else:
                        q_blend = q1
                    cand_q.append(q_blend)
                cand_n = [max(1, eval_counts[k][ci]) for ci in range(len(cands))]
                visited_acts = [c.action for c in cands]

                pi_imp = improved_policy_from_q(
                    lp_np[gi],
                    mask_np[gi],
                    float(pwin_np[gi]),
                    visited_acts,
                    cand_q,
                    cand_n,
                    c_visit=self.c_visit,
                    c_scale=self.c_scale,
                    prior_mix=0.05 if is_bs_skip else self.lp_prior_mix,
                    q_span_floor=self.q_span_floor,
                )

                # Prior-regularized selection with Stage-2 confirmation gate:
                # Stage 2 confirms/vetoes proposed overrides (requiring +0.015 rollout margin on Shop,
                # +0.04 on BlindSelect SKIP_BLIND) so rollout noise never causes spurious overrides.
                greedy_ci = next((ci for ci, c in enumerate(cands) if c.action == greedy_a), 0)
                if is_bs_skip and verified_q[k]:
                    best_ci = greedy_ci
                    g_vq = verified_q[k].get(greedy_ci, cand_q[greedy_ci])
                    for ci, vq in verified_q[k].items():
                        if ci != greedy_ci and vq >= g_vq + 0.04:
                            if vq > verified_q[k].get(best_ci, g_vq):
                                best_ci = ci
                else:
                    s1_scores = [
                        (best_q[k][ci] if best_q[k][ci] > -1e8 else float(pwin_np[gi]))
                        + 0.06 * float(lp_np[gi, cands[ci].action])
                        for ci in range(len(cands))
                    ]
                    best_ci = max(range(len(cands)), key=lambda ci: s1_scores[ci])
                    # Require a clear prior-regularized margin over greedy (stricter when build already clears boss)
                    p_boss_now = 0.0
                    if "shop_cap_ctx" in self.gmap:
                        sp_off = self.gmap["shop_cap_ctx"][0]
                        if float(raw_np[gi, sp_off]) > 0.5:
                            p_boss_now = float(raw_np[gi, sp_off + 3])
                    req_margin = 0.025 if p_boss_now >= 0.70 else 0.010
                    if best_ci != greedy_ci and s1_scores[best_ci] < s1_scores[greedy_ci] + req_margin:
                        best_ci = greedy_ci
                    if best_ci != greedy_ci and best_ci in verified_q[k] and greedy_ci in verified_q[k]:
                        if verified_q[k][best_ci] < verified_q[k][greedy_ci] + 0.015:
                            best_ci = greedy_ci
                chosen = cands[best_ci]
                overrode = (chosen.action != greedy_a) or (list(chosen.picks) != greedy_pks)
                if chosen.action != greedy_a:
                    self.overrides += 1

                pos_kl = mask_np[gi] & (pi_imp > 1e-12)
                if pos_kl.any():
                    lp_pos = np.maximum(-30.0, lp_np[gi][pos_kl].astype(np.float64))
                    pi_pos = pi_imp[pos_kl].astype(np.float64)
                    kl_val = float(np.clip(np.sum(pi_pos * (np.log(pi_pos) - lp_pos)), 0.0, 20.0))
                else:
                    kl_val = 0.0

                total_evals = sum(eval_counts[k])
                out_results.append(
                    SearchResult(
                        action=int(chosen.action),
                        picks=list(chosen.picks),
                        sel_spec=np.asarray(chosen.sel_spec, dtype=np.int32),
                        pick_masks=np.asarray(chosen.pick_masks, dtype=np.int32),
                        pi_improved=pi_imp,
                        q_root=float(cand_q[best_ci]),
                        v_prior=float(pwin_np[gi]),
                        conf=float(probs_np[gi, chosen.action]),
                        used_search=True,
                        overrode_greedy=overrode,
                        cand_count=len(cands),
                        worlds_evaluated=total_evals,
                        top3_str=_format_top3(probs_np[gi], mask_np[gi]),
                        note=f"shop_beam(d={self.shop_beam_depth},B={self.shop_beam_width}) q={cand_q[best_ci]:.3f} (v={pwin_np[gi]:.3f}, evals={total_evals})",
                        kl_prior=kl_val,
                        distill_action=int(chosen.action),
                        distill_picks=list(chosen.picks),
                        distill_sel_spec=np.asarray(chosen.sel_spec, dtype=np.int32),
                        distill_pick_masks=np.asarray(chosen.pick_masks, dtype=np.int32),
                    )
                )
            return out_results
        finally:
            if hasattr(self.model, "len_buckets"):
                self.model.len_buckets = prev_buckets
            for ev in owned_envs:
                ev.close()

    @staticmethod
    def _select_macro_vine_actions(
        mask_1d: np.ndarray,
        lp_1d: np.ndarray,
        st_name: str,
        *,
        max_arms: int,
        greedy_a: int,
        proposer_aids: Sequence[int] = (),
    ) -> list[int]:
        """Strictly bounded candidate selector (greedy + optional proposer arms + key boundary arms <= max_arms)."""
        selected: list[int] = []
        seen: set[int] = set()

        def add(aid: int) -> None:
            if len(selected) >= max_arms:
                return
            if 0 <= aid < len(mask_1d) and bool(mask_1d[aid]) and aid not in seen:
                if aid == _REORDER_ID and aid != greedy_a:
                    return
                seen.add(aid)
                selected.append(aid)

        add(int(greedy_a))
        for aid in proposer_aids[:2]:
            add(int(aid))
        if st_name == "BlindSelect":
            if bool(mask_1d[_SKIP_BLIND_ID]):
                add(_SKIP_BLIND_ID)
            if bool(mask_1d[_REROLL_BOSS_ID]):
                add(_REROLL_BOSS_ID)
        elif st_name == "Shop":
            if bool(mask_1d[_END_SHOP_ID]):
                add(_END_SHOP_ID)

        legal = np.flatnonzero(mask_1d)
        for aid_np in legal[np.argsort(-lp_1d[legal])]:
            if len(selected) >= max_arms:
                break
            add(int(aid_np))
        return selected

    def macro_vine_pool_cap(self) -> int:
        return max(64, min(int(self.max_workers), 2048))

    def has_pending_macro_vine(self) -> bool:
        return bool(self._mv_jobs)

    def macro_vine_load(self) -> int:
        active = len(self._mv_slot_meta) - len(self._mv_free_slots)
        return len(self._mv_queue) + max(0, active)

    def _prepare_macro_vine_candidates(
        self,
        envs: Sequence[BalatroEnv],
        st_list: Sequence[tuple[Any, ...]],
        mask_np: np.ndarray,
        lp_np: np.ndarray,
        greedy_a_np: np.ndarray,
        x_t: torch.Tensor,
        spec_t: torch.Tensor,
        hctx_t: torch.Tensor,
        hctx_np: np.ndarray,
        hand_h: torch.Tensor,
        glob_h: torch.Tensor,
        hand_info: tuple[torch.Tensor, ...],
        joker_h: torch.Tensor,
        *,
        use_amp: bool,
        g_pk_np: np.ndarray | None = None,
        return_seqs: bool = False,
    ) -> list[list[MacroCandidate]] | tuple[list[list[MacroCandidate]], list[list[list[tuple[int, tuple[int, ...]]]]]]:
        n_m = len(envs)
        proposer_aids_list: list[list[int]] = [[] for _ in range(n_m)]
        if self.proposer_model is not None and n_m > 0:
            prev_p_buckets = getattr(self.model, "len_buckets", 1) if hasattr(self.proposer_model, "len_buckets") else 1
            prev_p_buckets = getattr(self.proposer_model, "len_buckets", 1)
            try:
                if hasattr(self.proposer_model, "len_buckets"):
                    self.proposer_model.len_buckets = 1 if n_m <= 64 else prev_p_buckets
                with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                    p_logits, _, _, p_glob_h, _, _ = self.proposer_model(x_t, extra=True)
                    p_lp, _ = self.proposer_model.action_dist(
                        p_logits, p_glob_h, torch.from_numpy(mask_np).to(self.device)
                    )
                p_lp_np = p_lp.float().cpu().numpy()
                for k in range(n_m):
                    ga = int(greedy_a_np[k])
                    legal = np.flatnonzero(mask_np[k])
                    picks_k: list[int] = []
                    for aid_np in legal[np.argsort(-p_lp_np[k, legal])]:
                        aid_p = int(aid_np)
                        if aid_p != ga and aid_p != _REORDER_ID:
                            picks_k.append(aid_p)
                            if len(picks_k) >= 2:
                                break
                    proposer_aids_list[k] = picks_k
            finally:
                if hasattr(self.proposer_model, "len_buckets"):
                    self.proposer_model.len_buckets = prev_p_buckets

        seq_map: dict[int, list[list[tuple[int, tuple[int, ...]]]]] = {}
        if self.macro_shop_seq and g_pk_np is not None:
            seq_map = self._build_macro_seq_plans_batch(
                envs, st_list, mask_np, lp_np, greedy_a_np, g_pk_np, proposer_tops=proposer_aids_list
            )

        root_cands: list[list[MacroCandidate]] = [[] for _ in range(n_m)]
        cand_seqs_list: list[list[list[tuple[int, tuple[int, ...]]]]] = [[] for _ in range(n_m)]
        dec_rows: list[int] = []
        dec_aids: list[int] = []
        dec_meta: list[tuple[int, int, list[tuple[int, tuple[int, ...]]]]] = []
        for k in range(n_m):
            self.total_searches += 1
            self.shop_searches += 1
            ga = int(greedy_a_np[k])
            if k in seq_map and seq_map[k]:
                for sq in seq_map[k]:
                    aid0 = int(sq[0][0])
                    dec_rows.append(k)
                    dec_aids.append(aid0)
                    dec_meta.append((k, aid0, sq))
            else:
                aids = self._select_macro_vine_actions(
                    mask_np[k],
                    lp_np[k],
                    str(st_list[k][0]),
                    max_arms=self.macro_search_arms,
                    greedy_a=ga,
                    proposer_aids=proposer_aids_list[k],
                )
                for aid in aids:
                    dec_rows.append(k)
                    dec_aids.append(aid)
                    dec_meta.append((k, aid, [(aid, ())]))

        if dec_rows:
            r_idx = torch.tensor(dec_rows, device=self.device, dtype=torch.long)
            a_dec = torch.tensor(dec_aids, device=self.device, dtype=torch.long)
            pk_d, sp_d, pm_d = decode_greedy_picks_batch(
                self.model,
                a_dec,
                spec_t.index_select(0, r_idx),
                hctx_t.index_select(0, r_idx),
                hctx_np[np.asarray(dec_rows, dtype=np.int64)],
                hand_h.index_select(0, r_idx),
                glob_h.index_select(0, r_idx),
                tuple(t.index_select(0, r_idx) for t in hand_info),
                joker_h.index_select(0, r_idx),
                obs_t=x_t.index_select(0, r_idx),
                amp=use_amp,
            )
            pk_d_np = pk_d.cpu().numpy()
            sp_d_np = sp_d.cpu().numpy()
            pm_d_np = pm_d.cpu().numpy()
            for row_i, (k, aid, sq) in enumerate(dec_meta):
                pks = tuple(int(p) for p in pk_d_np[row_i] if int(p) >= 0)
                root_cands[k].append(
                    MacroCandidate(
                        action=aid,
                        picks=pks,
                        sel_spec=tuple(int(x) for x in sp_d_np[row_i]),
                        pick_masks=tuple(int(x) for x in pm_d_np[row_i]),
                    )
                )
                sq_fixed = [(int(aid), pks)] + list(sq[1:])
                cand_seqs_list[k].append(sq_fixed)
        if return_seqs:
            return root_cands, cand_seqs_list
        return root_cands

    def _macro_target_ante(self, start_ante: int) -> int:
        if self.macro_search_horizon_antes <= 0 or (
            self.macro_search_full_ante > 0 and int(start_ante) >= self.macro_search_full_ante
        ):
            return 99
        return int(start_ante) + self.macro_search_horizon_antes

    def _finalize_macro_vine_job(self, job: _MacroVineJob) -> SearchResult:
        cands = job.cands
        if not cands:
            p_vec = np.where(job.mask_row, job.probs_row, 0.0).astype(np.float32)
            s_p = float(p_vec.sum())
            if s_p > 0.0:
                p_vec /= s_p
            self._last_root_decision[job.game_id] = (job.decision_id, int(job.ga))
            return SearchResult(
                action=int(job.ga),
                picks=list(job.greedy_pks),
                sel_spec=np.zeros((4,), dtype=np.int32),
                pick_masks=np.zeros((5,), dtype=np.int32),
                pi_improved=p_vec,
                q_root=float(job.pwin_val),
                v_prior=float(job.pwin_val),
                conf=float(job.probs_row[job.ga]),
                used_search=False,
                overrode_greedy=False,
                top3_str=_format_top3(job.probs_row, job.mask_row),
                distill_action=int(job.ga),
                distill_picks=list(job.greedy_pks),
                distill_sel_spec=np.zeros((4,), dtype=np.int32),
                distill_pick_masks=np.zeros((5,), dtype=np.int32),
            )

        cand_q = [
            (sum(job.q_worlds[ci].values()) / len(job.q_worlds[ci]))
            if job.q_worlds[ci]
            else float(job.pwin_val)
            for ci in range(len(cands))
        ]
        cand_n = [len(job.q_worlds[ci]) for ci in range(len(cands))]
        greedy_ci = job.greedy_ci
        rivals = [ci for ci in range(len(cands)) if ci != greedy_ci]
        best_ci = greedy_ci
        margin_info = "no_rival"
        if rivals:
            best_rival_ci = max(rivals, key=lambda ci: (cand_n[ci], cand_q[ci], float(job.lp_row[cands[ci].action])))
            shared_w = sorted(set(job.q_worlds[best_rival_ci].keys()) & set(job.q_worlds[greedy_ci].keys()))
            if len(shared_w) >= 2:
                diffs = np.array(
                    [job.q_worlds[best_rival_ci][w] - job.q_worlds[greedy_ci][w] for w in shared_w],
                    dtype=np.float64,
                )
                mean_diff = float(diffs.mean())
                se_paired = float(diffs.std(ddof=1) / math.sqrt(len(diffs)))
                base_margin = self.macro_search_min_margin + (0.01 if cands[best_rival_ci].action == _SKIP_BLIND_ID else 0.0)
                req_margin = max(base_margin, self.macro_search_se_mult * se_paired)
                if mean_diff >= req_margin:
                    best_ci = best_rival_ci
                margin_info = f"d={mean_diff:+.3f} se={se_paired:.3f} req={req_margin:.3f}"

        chosen = cands[best_ci]
        overrode = (chosen.action != job.ga) or (list(chosen.picks) != job.greedy_pks)
        if best_ci != greedy_ci:
            self.overrides += 1
        if best_ci != greedy_ci and job.cand_seqs is not None and len(job.cand_seqs[best_ci]) > 1:
            self._active_seq_plan[job.game_id] = deque(job.cand_seqs[best_ci][1:])
        else:
            self._active_seq_plan.pop(job.game_id, None)

        pi_imp, ca_arr, cq_arr, cp_arr, cv_arr = _build_completed_q_policy(
            cands,
            cand_q,
            job.mask_row,
            job.probs_row,
            job.lp_row,
            float(cand_q[greedy_ci]) if greedy_ci < len(cand_q) else float(job.pwin_val),
            c_scale=self.c_scale,
            chosen_action=(int(chosen.action) if overrode else -1),
            greedy_action=int(job.ga),
        )
        pos_kl = job.mask_row & (pi_imp > 1e-12)
        kl_val = (
            float(
                np.clip(
                    np.sum(
                        pi_imp[pos_kl].astype(np.float64)
                        * (np.log(pi_imp[pos_kl].astype(np.float64)) - np.maximum(-30.0, job.lp_row[pos_kl].astype(np.float64)))
                    ),
                    0.0,
                    20.0,
                )
            )
            if pos_kl.any()
            else 0.0
        )
        w1 = min(self.macro_search_stage1_worlds, self.macro_search_worlds)
        self._last_root_decision[job.game_id] = (job.decision_id, int(chosen.action))
        return SearchResult(
            action=int(chosen.action),
            picks=list(chosen.picks),
            sel_spec=np.asarray(chosen.sel_spec, dtype=np.int32),
            pick_masks=np.asarray(chosen.pick_masks, dtype=np.int32),
            pi_improved=pi_imp,
            q_root=float(cand_q[best_ci]),
            v_prior=float(job.pwin_val),
            conf=float(job.probs_row[chosen.action]),
            used_search=True,
            overrode_greedy=overrode,
            cand_count=len(cands),
            worlds_evaluated=sum(cand_n),
            top3_str=_format_top3(job.probs_row, job.mask_row),
            note=f"macro_sh(H={'full' if job.tgt_ante >= 99 else self.macro_search_horizon_antes},A={len(cands)},W={w1}->{self.macro_search_worlds},{margin_info}) q={cand_q[best_ci]:.3f} (v={job.pwin_val:.3f})",
            kl_prior=kl_val,
            distill_action=int(chosen.action),
            distill_picks=list(chosen.picks),
            distill_sel_spec=np.asarray(chosen.sel_spec, dtype=np.int32),
            distill_pick_masks=np.asarray(chosen.pick_masks, dtype=np.int32),
            is_full_search=True,
            cand_actions=ca_arr,
            cand_qs=cq_arr,
            cand_priors=cp_arr,
            cand_valid=cv_arr,
        )

    @torch.no_grad()
    def submit_macro_vine_batch(
        self,
        slot_keys: Sequence[int],
        envs: Sequence[BalatroEnv],
        infos: Sequence[dict[str, Any]],
        game_ids: Sequence[int],
        decision_ids: Sequence[int],
    ) -> list[tuple[int, SearchResult]]:
        """Enqueues parked games into the persistent async Macro-Vine FIFO queue."""
        bsz = len(envs)
        if bsz == 0:
            return []
        was_training = self.model.training
        prev_buckets = getattr(self.model, "len_buckets", 1)
        self.model.eval()
        use_amp = bool(self.amp and self.device.type == "cuda")
        try:
            if hasattr(self.model, "len_buckets"):
                self.model.len_buckets = 1 if bsz <= 64 else prev_buckets
            raw_np = np.stack([e.obs_buffer for e in envs], axis=0)
            sel_np = np.stack([e._selbuf for e in envs], axis=0)
            mask_np = np.stack([inf["action_mask"] for inf in infos], axis=0).astype(bool)
            for k in range(bsz):
                gid_k = int(game_ids[k])
                did_k = int(decision_ids[k])
                prev = self._last_root_decision.get(gid_k)
                if prev is not None and prev[0] == did_k - 1 and prev[1] == _REORDER_ID and int(mask_np[k].sum()) > 1:
                    mask_np[k, _REORDER_ID] = False
            spec_np = np.stack([inf["sel_spec"] for inf in infos], axis=0)
            hctx_np = np.stack([inf["hand_ctx"] for inf in infos], axis=0)
            x_t = torch.cat([torch.from_numpy(raw_np).to(self.device), torch.from_numpy(sel_np).to(self.device)], dim=1)
            mask_t = torch.from_numpy(mask_np).to(self.device)
            spec_t = torch.from_numpy(spec_np).to(self.device).long()
            hctx_t = torch.from_numpy(hctx_np).to(self.device)

            has_folds = getattr(self.model, "critic_folds", None) is not None
            sf_root = torch.tensor([int(g) for g in game_ids], device=self.device, dtype=torch.long) if (has_folds or self.critic_fold_models) else None
            with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                out_r = self.model(x_t, extra=True, return_folds=True) if has_folds else self.model(x_t, extra=True)
                logits, val_t, hand_h, glob_h, hand_info, joker_h = out_r[:6]
                fold_lg_r = out_r[6] if (has_folds and len(out_r) > 6) else None
                lp_a, _ = self.model.action_dist(logits, glob_h, mask_t)
                if self.critic_fold_models:
                    pwin_t = predict_pwin_tensor(
                        self.model,
                        x_t,
                        amp=use_amp,
                        value_source=self.value_source,
                        critic_is_pwin=self.critic_is_pwin,
                        seed_folds=sf_root,
                        critic_fold_models=self.critic_fold_models,
                        lcb_beta=self.critic_lcb_beta,
                    )
                elif has_folds and fold_lg_r is not None and (
                    self.value_source == "value" or self.critic_is_pwin or getattr(self.model, "critic_type", "") == "hl_gauss_pwin"
                ):
                    pwin_t = self.model.critic_folds.aggregate_lcb(
                        self.model.critic_folds.values_from_logits(fold_lg_r), sf_root, lcb_beta=self.critic_lcb_beta
                    ).clamp(0.0, 1.0)
                else:
                    pwin_t = extract_pwin(
                        self.model, glob_h[:, 0], val_t, value_source=self.value_source, critic_is_pwin=self.critic_is_pwin
                    )
            greedy_a_t = lp_a.argmax(dim=-1)
            g_pk_t, _, _ = decode_greedy_picks_batch(
                self.model, greedy_a_t, spec_t, hctx_t, hctx_np, hand_h, glob_h, hand_info, joker_h, obs_t=x_t, amp=use_amp
            )
            greedy_a_np = greedy_a_t.cpu().numpy()
            g_pk_np = g_pk_t.cpu().numpy()
            probs_np = lp_a.exp().float().cpu().numpy()
            lp_np = lp_a.float().cpu().numpy()
            pwin_np = pwin_t.float().cpu().numpy()
            st_list = [e.status() for e in envs]

            root_cands, cand_seqs_list = self._prepare_macro_vine_candidates(
                envs, st_list, mask_np, lp_np, greedy_a_np, x_t, spec_t, hctx_t, hctx_np, hand_h, glob_h, hand_info, joker_h,
                use_amp=use_amp, g_pk_np=g_pk_np, return_seqs=True,
            )

            immediate: list[tuple[int, SearchResult]] = []
            w1 = min(self.macro_search_stage1_worlds, self.macro_search_worlds)
            for k in range(bsz):
                gid_k = int(game_ids[k])
                did_k = int(decision_ids[k])
                rnd_key = (int(st_list[k][2]), str(st_list[k][0]))
                self._last_macro_search_round[gid_k] = rnd_key
                self._macro_searches_per_game[gid_k] = self._macro_searches_per_game.get(gid_k, 0) + 1

                cands = root_cands[k]
                c_seqs = cand_seqs_list[k] if k < len(cand_seqs_list) else None
                ga = int(greedy_a_np[k])
                greedy_pks = [int(p) for p in g_pk_np[k] if int(p) >= 0]
                if self.macro_shop_seq and str(st_list[k][0]) == "Shop" and cands:
                    greedy_ci = 0
                else:
                    greedy_ci = next((ci for ci, c in enumerate(cands) if c.action == ga), 0) if cands else 0
                start_ante = int(st_list[k][1])
                tgt_ante = self._macro_target_ante(start_ante)

                self._mv_next_job_id += 1
                jid = self._mv_next_job_id
                job = _MacroVineJob(
                    job_id=jid,
                    slot_key=int(slot_keys[k]),
                    env=envs[k],
                    game_id=gid_k,
                    decision_id=did_k,
                    tgt_ante=tgt_ante,
                    cands=cands,
                    greedy_ci=greedy_ci,
                    ga=ga,
                    greedy_pks=greedy_pks,
                    mask_row=mask_np[k].copy(),
                    probs_row=probs_np[k].copy(),
                    lp_row=lp_np[k].copy(),
                    pwin_val=float(pwin_np[k]),
                    q_worlds=[{} for _ in range(len(cands))],
                    stage=1,
                    pending_tasks=len(cands) * w1 if len(cands) > 1 else 0,
                    cand_seqs=c_seqs,
                )
                if len(cands) <= 1:
                    immediate.append((int(slot_keys[k]), self._finalize_macro_vine_job(job)))
                else:
                    self._mv_jobs[jid] = job
                    for ci in range(len(cands)):
                        for w in range(w1):
                            ws = _world_seed(gid_k, did_k, w, 777)
                            self._mv_queue.append((jid, ci, w, ws))
            return immediate
        finally:
            if hasattr(self.model, "len_buckets"):
                self.model.len_buckets = prev_buckets
            if was_training:
                self.model.train()

    @torch.no_grad()
    def step_macro_vine_pool(self, *, max_steps: int = 16) -> list[tuple[int, SearchResult]]:
        """Advances the persistent FIFO rollout pool up to `max_steps` iterations and returns completed decisions."""
        if not self._mv_jobs:
            return []
        was_training = self.model.training
        prev_buckets = getattr(self.model, "len_buckets", 1)
        self.model.eval()
        use_amp = bool(self.amp and self.device.type == "cuda")
        has_folds = getattr(self.model, "critic_folds", None) is not None
        cap = self.macro_vine_pool_cap()
        if self._mv_vec is None:
            self._mv_vec = BalatroVecEnv(
                cap,
                threads=min(self.threads, cap),
                max_steps=3000,
                endless_ante=8,
                reorder_mask=self.reorder_mask,
                joker_filters=bool(getattr(self.model, "joker_filters", False)),
                obs_hide_face_down=True,
                disable_softlocks=True,
                auto_cashout=True,
            )
            self._mv_slot_meta = [None] * cap
            self._mv_free_slots = list(range(cap))
            self._mv_last_act = np.full(cap, -1, dtype=np.int32)
        vec = self._mv_vec
        w1 = min(self.macro_search_stage1_worlds, self.macro_search_worlds)
        hor_steps = 140 * max(1, self.macro_search_horizon_antes)

        completed: list[tuple[int, SearchResult]] = []
        pending_leaves: list[tuple[int, int, int, int, np.ndarray, np.ndarray]] = []

        def _on_world_done(jid: int, ci: int, w: int, val: float) -> None:
            job = self._mv_jobs.get(jid)
            if job is None:
                return
            job.q_worlds[ci][w] = val
            job.pending_tasks -= 1
            if job.pending_tasks > 0:
                return
            if job.stage == 1 and self.macro_search_worlds > w1 and len(job.cands) > 1:
                q1 = [
                    (sum(job.q_worlds[c_i].values()) / len(job.q_worlds[c_i]))
                    if job.q_worlds[c_i]
                    else float(job.pwin_val)
                    for c_i in range(len(job.cands))
                ]
                rivals = [c_i for c_i in range(len(job.cands)) if c_i != job.greedy_ci]
                best_rival_ci = max(rivals, key=lambda c_i: (q1[c_i], float(job.lp_row[job.cands[c_i].action])))
                if q1[best_rival_ci] >= q1[job.greedy_ci] - 0.02:
                    job.stage = 2
                    n_w2 = self.macro_search_worlds - w1
                    job.pending_tasks = 2 * n_w2
                    for c_i in (job.greedy_ci, best_rival_ci):
                        for w_i in range(w1, self.macro_search_worlds):
                            ws_i = _world_seed(job.game_id, job.decision_id, w_i, 777)
                            self._mv_queue.append((jid, c_i, w_i, ws_i))
                    return
            self._mv_jobs.pop(jid, None)
            completed.append((job.slot_key, self._finalize_macro_vine_job(job)))

        def _flush_leaves() -> None:
            if not pending_leaves:
                return
            self.total_leaf_evals += len(pending_leaves)
            raw_l = torch.from_numpy(np.stack([x[4] for x in pending_leaves], axis=0)).to(self.device)
            sel_l = torch.from_numpy(np.stack([x[5] for x in pending_leaves], axis=0)).to(self.device)
            obs_l = torch.cat([raw_l, sel_l], dim=1)
            sf_leaf = (
                torch.tensor([x[3] for x in pending_leaves], device=self.device, dtype=torch.long)
                if (has_folds or self.critic_fold_models)
                else None
            )
            pwin_t = predict_pwin_from_obs(
                self.model,
                obs_l,
                amp=use_amp,
                value_source=self.value_source,
                critic_is_pwin=self.critic_is_pwin,
                seed_folds=sf_leaf,
                critic_fold_models=self.critic_fold_models,
                lcb_beta=self.critic_lcb_beta,
            )
            pv_np = pwin_t.float().cpu().numpy()
            items = list(pending_leaves)
            pending_leaves.clear()
            for idx_p, (jid_p, ci_p, w_p, _, _, _) in enumerate(items):
                _on_world_done(jid_p, ci_p, w_p, float(pv_np[idx_p]))

        try:
            for _ in range(max(1, int(max_steps))):
                if self._mv_free_slots and self._mv_queue:
                    load_idx: list[int] = []
                    load_envs: list[BalatroEnv] = []
                    load_seeds: list[int] = []
                    while self._mv_free_slots and self._mv_queue:
                        jid, ci, w, ws = self._mv_queue.popleft()
                        job = self._mv_jobs.get(jid)
                        if job is None:
                            continue
                        s_i = self._mv_free_slots.pop()
                        cand = job.cands[ci]
                        # [jid, ci, w, tgt_a, gid, steps, first_step, init_a, init_pks, last_a, seq_pos]
                        self._mv_slot_meta[s_i] = [jid, ci, w, job.tgt_ante, job.game_id, 0, True, cand.action, cand.picks, -1, 1]
                        self._mv_last_act[s_i] = -1
                        load_idx.append(s_i)
                        load_envs.append(job.env)
                        load_seeds.append(ws)
                    if load_idx:
                        vec.load_slots(load_idx, load_envs, load_seeds)

                active_slots = [i for i, m in enumerate(self._mv_slot_meta) if m is not None]
                if not active_slots:
                    break

                a_np = np.zeros(cap, dtype=np.int32)
                pk_np = np.full((cap, 5), -1, dtype=np.int32)
                cont_slots: list[int] = []
                first_slots: list[int] = []
                obs_buf = vec.obs_buffer
                vec_masks = vec._masks.view(bool)
                for i in active_slots:
                    sm = self._mv_slot_meta[i]
                    assert sm is not None
                    if sm[6]:
                        first_slots.append(i)
                    else:
                        seq_handled = False
                        job_s = self._mv_jobs.get(int(sm[0]))
                        if job_s is not None and job_s.cand_seqs is not None and len(sm) > 10:
                            c_seq = job_s.cand_seqs[int(sm[1])]
                            s_pos = int(sm[10])
                            if s_pos < len(c_seq):
                                na, npks = c_seq[s_pos]
                                if 0 <= na < vec_masks.shape[1] and bool(vec_masks[i, na]):
                                    sm[7] = int(na)
                                    sm[8] = npks
                                    sm[10] = s_pos + 1
                                    sm[6] = True
                                    first_slots.append(i)
                                    seq_handled = True
                                else:
                                    sm[10] = len(c_seq)
                        if not seq_handled:
                            cont_slots.append(i)

                if cont_slots:
                    use_full_vec = len(cont_slots) >= (cap // 2)
                    if hasattr(self.model, "len_buckets"):
                        self.model.len_buckets = 1 if len(cont_slots) <= 64 else prev_buckets
                    if use_full_vec:
                        mask_c = vec_masks.copy()
                        ro_block = (self._mv_last_act == _REORDER_ID) & (mask_c.sum(axis=1) > 1)
                        if ro_block.any():
                            mask_c[ro_block, _REORDER_ID] = False
                        obs_c = torch.cat(
                            [
                                torch.from_numpy(obs_buf).to(self.device),
                                torch.from_numpy(vec._sel).to(self.device),
                            ],
                            dim=1,
                        )
                        m_c_t = torch.from_numpy(mask_c).to(self.device)
                        spec_c_t = torch.from_numpy(vec._specs).to(self.device).long()
                        hctx_c_np = vec._hctx
                        hctx_c_t = torch.from_numpy(hctx_c_np).to(self.device)
                    else:
                        c_arr = np.asarray(cont_slots, dtype=np.int64)
                        mask_c = vec_masks[c_arr].copy()
                        ro_block = (self._mv_last_act[c_arr] == _REORDER_ID) & (mask_c.sum(axis=1) > 1)
                        if ro_block.any():
                            mask_c[ro_block, _REORDER_ID] = False
                        obs_c = torch.cat(
                            [
                                torch.from_numpy(obs_buf[c_arr]).to(self.device),
                                torch.from_numpy(vec._sel[c_arr]).to(self.device),
                            ],
                            dim=1,
                        )
                        m_c_t = torch.from_numpy(mask_c).to(self.device)
                        spec_c_t = torch.from_numpy(vec._specs[c_arr]).to(self.device).long()
                        hctx_c_np = vec._hctx[c_arr]
                        hctx_c_t = torch.from_numpy(hctx_c_np).to(self.device)

                    if use_full_vec:
                        acts_c_np, pks_c_np = self._act_split_combat(
                            obs_c,
                            m_c_t,
                            spec_c_t,
                            hctx_c_t,
                            hctx_c_np,
                            obs_buf,
                            use_amp=use_amp,
                            greedy=True,
                        )
                    else:
                        acts_c_np, pks_c_np = self._act_split_combat(
                            obs_c,
                            m_c_t,
                            spec_c_t,
                            hctx_c_t,
                            hctx_c_np,
                            obs_buf[c_arr],
                            use_amp=use_amp,
                            greedy=True,
                        )
                    use_rollout_cs = bool(self.combat_solver and self.rollout_combat_solver)
                    if use_full_vec:
                        a_np[:] = acts_c_np
                        pk_np[:] = pks_c_np
                        self._mv_last_act[:] = acts_c_np
                        if use_rollout_cs and self._sc_off is not None:
                            st_c = np.argmax(obs_buf[:, self._sc_off : self._sc_off + 10], axis=1)
                            combat_mask_arr = np.isin(st_c, (0, 1, 3)).astype(np.uint8)
                        else:
                            combat_mask_arr = None
                    else:
                        a_np[c_arr] = acts_c_np
                        pk_np[c_arr] = pks_c_np
                        self._mv_last_act[c_arr] = acts_c_np
                        if use_rollout_cs and self._sc_off is not None:
                            combat_mask_arr = np.zeros(cap, dtype=np.uint8)
                            st_c = np.argmax(obs_buf[c_arr, self._sc_off : self._sc_off + 10], axis=1)
                            combat_mask_arr[c_arr] = np.isin(st_c, (0, 1, 3)).astype(np.uint8)
                        else:
                            combat_mask_arr = None
                    if combat_mask_arr is not None and combat_mask_arr.any():
                        vec.apply_combat_solver(
                            a_np,
                            pk_np,
                            combat_mask_arr,
                            full_combat=self.full_combat,
                            fast_guard=True,
                        )

                for i in first_slots:
                    sm = self._mv_slot_meta[i]
                    assert sm is not None
                    a_np[i] = int(sm[7])
                    pk_np[i] = -1
                    for k_p, pv in enumerate(sm[8][:5]):
                        pk_np[i, k_p] = pv
                    sm[6] = False
                    self._mv_last_act[i] = int(sm[7])

                self.total_rollout_steps += len(active_slots)
                o, _, term, trunc, info = vec.step(a_np, pk_np)
                sc_off_v = self._sc_off
                need_statuses = sc_off_v is None and any(
                    m is not None and int(m[3]) < 99 for m in self._mv_slot_meta
                )
                statuses = vec.game_statuses() if need_statuses else None
                obs_buf = vec.obs_buffer

                for i in active_slots:
                    sm = self._mv_slot_meta[i]
                    assert sm is not None
                    sm[5] += 1
                    jid, ci_t, w_t, tgt_a, gid_t, steps_t = int(sm[0]), int(sm[1]), int(sm[2]), int(sm[3]), int(sm[4]), int(sm[5])
                    max_vine_steps_t = 450 if tgt_a >= 99 else hor_steps
                    is_done = bool(term[i] or trunc[i])
                    if is_done:
                        won = bool(info["won"][i])
                        self._mv_slot_meta[i] = None
                        self._mv_last_act[i] = -1
                        self._mv_free_slots.append(i)
                        _on_world_done(jid, ci_t, w_t, 1.0 if won else 0.0)
                        continue
                    if tgt_a < 99:
                        if sc_off_v is not None:
                            st_idx_i = int(np.argmax(obs_buf[i, sc_off_v : sc_off_v + 10]))
                            ante_s = int(round(float(obs_buf[i, sc_off_v + 10])))
                            rwon_s = bool(obs_buf[i, sc_off_v + 45] > 0.5)
                            term_s = st_idx_i == 9
                            is_shop_s = st_idx_i == 3
                        else:
                            assert statuses is not None
                            st_s, ante_s, _, _, _, rwon_s, term_s = statuses[i]
                            is_shop_s = st_s == "Shop"
                        if rwon_s or ante_s > 8:
                            self._mv_slot_meta[i] = None
                            self._mv_last_act[i] = -1
                            self._mv_free_slots.append(i)
                            _on_world_done(jid, ci_t, w_t, 1.0)
                            continue
                        if term_s:
                            self._mv_slot_meta[i] = None
                            self._mv_last_act[i] = -1
                            self._mv_free_slots.append(i)
                            _on_world_done(jid, ci_t, w_t, 0.0)
                            continue
                        if (ante_s >= tgt_a and is_shop_s) or steps_t >= max_vine_steps_t:
                            pending_leaves.append((jid, ci_t, w_t, gid_t, obs_buf[i].copy(), o["selection"][i].copy()))
                            self._mv_slot_meta[i] = None
                            self._mv_last_act[i] = -1
                            self._mv_free_slots.append(i)
                    elif steps_t >= max_vine_steps_t:
                        pending_leaves.append((jid, ci_t, w_t, gid_t, obs_buf[i].copy(), o["selection"][i].copy()))
                        self._mv_slot_meta[i] = None
                        self._mv_last_act[i] = -1
                        self._mv_free_slots.append(i)
                if len(pending_leaves) >= 128:
                    _flush_leaves()
            _flush_leaves()
            return completed
        finally:
            if hasattr(self.model, "len_buckets"):
                self.model.len_buckets = prev_buckets
            if was_training:
                self.model.train()

    @torch.no_grad()
    def _run_macro_vine_batch(
        self,
        envs: Sequence[BalatroEnv],
        st_list: Sequence[tuple[Any, ...]],
        game_ids: Sequence[int],
        decision_ids: Sequence[int],
        macro_gi: list[int],
        raw_np: np.ndarray,
        mask_np: np.ndarray,
        spec_np: np.ndarray,
        hctx_np: np.ndarray,
        probs_np: np.ndarray,
        lp_np: np.ndarray,
        pwin_np: np.ndarray,
        greedy_a_np: np.ndarray,
        g_pk_np: np.ndarray,
        x_t: torch.Tensor,
        spec_t: torch.Tensor,
        hctx_t: torch.Tensor,
        hand_h: torch.Tensor,
        glob_h: torch.Tensor,
        hand_info: tuple[torch.Tensor, ...],
        joker_h: torch.Tensor,
        *,
        use_amp: bool,
    ) -> list[SearchResult]:
        """Stage 3: 2-stage Sequential Halving (`W1 -> W_total`) CRN Macro Search with paired-SE override gating."""
        n_m = len(macro_gi)
        prev_buckets = getattr(self.model, "len_buckets", 1)
        has_folds = getattr(self.model, "critic_folds", None) is not None
        try:
            proposer_aids_list: list[list[int]] = [[] for _ in range(n_m)]
            if self.proposer_model is not None and n_m > 0:
                prev_p_buckets = getattr(self.proposer_model, "len_buckets", 1)
                try:
                    if hasattr(self.proposer_model, "len_buckets"):
                        self.proposer_model.len_buckets = 1 if n_m <= 64 else prev_p_buckets
                    m_arr = np.asarray(macro_gi, dtype=np.int64)
                    m_idx_t = torch.from_numpy(m_arr).to(self.device)
                    x_m = x_t.index_select(0, m_idx_t)
                    mask_m = torch.from_numpy(mask_np[m_arr]).to(self.device)
                    with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                        p_logits, _, _, p_glob_h, _, _ = self.proposer_model(x_m, extra=True)
                        p_lp, _ = self.proposer_model.action_dist(p_logits, p_glob_h, mask_m)
                    p_lp_np = p_lp.float().cpu().numpy()
                    for k, gi in enumerate(macro_gi):
                        ga = int(greedy_a_np[gi])
                        legal = np.flatnonzero(mask_np[gi])
                        picks_k: list[int] = []
                        for aid_np in legal[np.argsort(-p_lp_np[k, legal])]:
                            aid_p = int(aid_np)
                            if aid_p != ga and aid_p != _REORDER_ID:
                                picks_k.append(aid_p)
                                if len(picks_k) >= 2:
                                    break
                        proposer_aids_list[k] = picks_k
                finally:
                    if hasattr(self.proposer_model, "len_buckets"):
                        self.proposer_model.len_buckets = prev_p_buckets

            root_cands: list[list[MacroCandidate]] = [[] for _ in range(n_m)]
            dec_rows: list[int] = []
            dec_aids: list[int] = []
            dec_meta: list[tuple[int, int]] = []

            for k, gi in enumerate(macro_gi):
                self.total_searches += 1
                self.shop_searches += 1
                ga = int(greedy_a_np[gi])
                aids = self._select_macro_vine_actions(
                    mask_np[gi],
                    lp_np[gi],
                    str(st_list[gi][0]),
                    max_arms=self.macro_search_arms,
                    greedy_a=ga,
                    proposer_aids=proposer_aids_list[k],
                )
                for aid in aids:
                    dec_rows.append(gi)
                    dec_aids.append(aid)
                    dec_meta.append((k, aid))

            if dec_rows:
                r_idx = torch.tensor(dec_rows, device=self.device, dtype=torch.long)
                a_dec = torch.tensor(dec_aids, device=self.device, dtype=torch.long)
                pk_d, sp_d, pm_d = decode_greedy_picks_batch(
                    self.model,
                    a_dec,
                    spec_t.index_select(0, r_idx),
                    hctx_t.index_select(0, r_idx),
                    hctx_np[np.asarray(dec_rows, dtype=np.int64)],
                    hand_h.index_select(0, r_idx),
                    glob_h.index_select(0, r_idx),
                    tuple(t.index_select(0, r_idx) for t in hand_info),
                    joker_h.index_select(0, r_idx),
                    obs_t=x_t.index_select(0, r_idx),
                    amp=use_amp,
                )
                pk_d_np = pk_d.cpu().numpy()
                sp_d_np = sp_d.cpu().numpy()
                pm_d_np = pm_d.cpu().numpy()
                for row_i, (k, aid) in enumerate(dec_meta):
                    pks = tuple(int(p) for p in pk_d_np[row_i] if int(p) >= 0)
                    root_cands[k].append(
                        MacroCandidate(
                            action=aid,
                            picks=pks,
                            sel_spec=tuple(int(x) for x in sp_d_np[row_i]),
                            pick_masks=tuple(int(x) for x in pm_d_np[row_i]),
                        )
                    )

            q_worlds: list[list[dict[int, float]]] = [[{} for _ in range(len(root_cands[k]))] for k in range(n_m)]
            w1 = min(self.macro_search_stage1_worlds, self.macro_search_worlds)
            stage1_tasks: list[tuple[int, int, int, int, int, int, int]] = []
            for k, gi in enumerate(macro_gi):
                start_ante = int(st_list[gi][1])
                tgt_ante = self._macro_target_ante(start_ante)
                gid_i = int(game_ids[gi])
                did_i = int(decision_ids[gi])
                for ci in range(len(root_cands[k])):
                    for w in range(w1):
                        ws = _world_seed(gid_i, did_i, w, 777)
                        stage1_tasks.append((k, ci, gi, w, ws, tgt_ante, gid_i))

            if stage1_tasks:
                vec = self._ensure_vec(max(min(self.max_workers, len(stage1_tasks)), 64))
                cap = vec.n
                hor_steps = 140 * max(1, self.macro_search_horizon_antes)

                def _eval_vine_tasks(tasks_list: list[tuple[int, int, int, int, int, int, int]]) -> None:
                    if not tasks_list:
                        return
                    slot_meta: list[list[Any] | None] = [None] * cap
                    free_slots = list(range(cap))
                    cursor = 0
                    pending_leaves: list[tuple[int, int, int, int, np.ndarray, np.ndarray]] = []

                    def flush_vine_leaves() -> None:
                        if not pending_leaves:
                            return
                        self.total_leaf_evals += len(pending_leaves)
                        raw_l = torch.from_numpy(np.stack([x[4] for x in pending_leaves], axis=0)).to(self.device)
                        sel_l = torch.from_numpy(np.stack([x[5] for x in pending_leaves], axis=0)).to(self.device)
                        obs_l = torch.cat([raw_l, sel_l], dim=1)
                        sf_leaf = (
                            torch.tensor([x[3] for x in pending_leaves], device=self.device, dtype=torch.long)
                            if (has_folds or self.critic_fold_models)
                            else None
                        )
                        pwin_t = predict_pwin_from_obs(
                            self.model,
                            obs_l,
                            amp=use_amp,
                            value_source=self.value_source,
                            critic_is_pwin=self.critic_is_pwin,
                            seed_folds=sf_leaf,
                            critic_fold_models=self.critic_fold_models,
                            lcb_beta=self.critic_lcb_beta,
                        )
                        pv_np = pwin_t.float().cpu().numpy()
                        for idx_p, (k_p, ci_p, w_p, _, _, _) in enumerate(pending_leaves):
                            q_worlds[k_p][ci_p][w_p] = float(pv_np[idx_p])
                        pending_leaves.clear()

                    while cursor < len(tasks_list) or any(m is not None for m in slot_meta):
                        if free_slots and cursor < len(tasks_list):
                            load_idx: list[int] = []
                            load_envs: list[BalatroEnv] = []
                            load_seeds: list[int] = []
                            while free_slots and cursor < len(tasks_list):
                                s_i = free_slots.pop()
                                k_t, ci_t, gi_t, w_t, ws_t, tgt_a, gid_t = tasks_list[cursor]
                                cand = root_cands[k_t][ci_t]
                                cursor += 1
                                slot_meta[s_i] = [k_t, ci_t, w_t, tgt_a, gid_t, 0, True, cand.action, cand.picks, -1]
                                load_idx.append(s_i)
                                load_envs.append(envs[gi_t])
                                load_seeds.append(ws_t)
                            vec.load_slots(load_idx, load_envs, load_seeds)

                        active_slots = [i for i, m in enumerate(slot_meta) if m is not None]
                        if not active_slots:
                            break

                        a_np = np.zeros(cap, dtype=np.int32)
                        pk_np = np.full((cap, 5), -1, dtype=np.int32)
                        cont_slots: list[int] = []
                        obs_buf = vec.obs_buffer
                        vec_masks = vec._masks.view(bool)

                        for i in active_slots:
                            sm = slot_meta[i]
                            assert sm is not None
                            if sm[6]:
                                a_np[i] = int(sm[7])
                                for k_p, pv in enumerate(sm[8][:5]):
                                    pk_np[i, k_p] = pv
                                sm[6] = False
                                sm[9] = int(sm[7])
                            else:
                                cont_slots.append(i)

                        if cont_slots:
                            if hasattr(self.model, "len_buckets"):
                                self.model.len_buckets = 1 if len(cont_slots) <= 64 else prev_buckets
                            c_arr = np.asarray(cont_slots, dtype=np.int64)
                            mask_c = vec_masks[c_arr].copy()
                            for loc, s_i in enumerate(cont_slots):
                                sm = slot_meta[s_i]
                                if sm is not None and sm[9] == _REORDER_ID and int(mask_c[loc].sum()) > 1:
                                    mask_c[loc, _REORDER_ID] = False
                            obs_c = torch.cat(
                                [
                                    torch.from_numpy(obs_buf[c_arr]).to(self.device),
                                    torch.from_numpy(vec._sel[c_arr]).to(self.device),
                                ],
                                dim=1,
                            )
                            m_c_t = torch.from_numpy(mask_c).to(self.device)
                            spec_c_t = torch.from_numpy(vec._specs[c_arr]).to(self.device).long()
                            hctx_c_np = vec._hctx[c_arr]
                            hctx_c_t = torch.from_numpy(hctx_c_np).to(self.device)
                            acts_c_np, pks_c_np = self._act_split_combat(
                                obs_c,
                                m_c_t,
                                spec_c_t,
                                hctx_c_t,
                                hctx_c_np,
                                obs_buf[c_arr],
                                use_amp=use_amp,
                                greedy=True,
                            )
                            a_np[c_arr] = acts_c_np
                            pk_np[c_arr] = pks_c_np
                            for loc, s_i in enumerate(cont_slots):
                                sm = slot_meta[s_i]
                                if sm is not None:
                                    sm[9] = int(acts_c_np[loc])
                            if self.combat_solver and self.rollout_combat_solver and self._sc_off is not None:
                                combat_mask_arr = np.zeros(cap, dtype=np.uint8)
                                st_c = np.argmax(obs_buf[c_arr, self._sc_off : self._sc_off + 10], axis=1)
                                combat_mask_arr[c_arr] = np.isin(st_c, (0, 1, 3)).astype(np.uint8)
                                if combat_mask_arr.any():
                                    vec.apply_combat_solver(
                                        a_np,
                                        pk_np,
                                        combat_mask_arr,
                                        full_combat=self.full_combat,
                                        fast_guard=True,
                                    )

                        self.total_rollout_steps += len(active_slots)
                        o, _, term, trunc, info = vec.step(a_np, pk_np)
                        sc_off_v = self._sc_off
                        statuses = vec.game_statuses() if sc_off_v is None else None
                        obs_buf = vec.obs_buffer

                        for i in active_slots:
                            sm = slot_meta[i]
                            assert sm is not None
                            sm[5] += 1
                            k_t, ci_t, w_t, tgt_a, gid_t, steps_t = int(sm[0]), int(sm[1]), int(sm[2]), int(sm[3]), int(sm[4]), int(sm[5])
                            max_vine_steps_t = 450 if tgt_a >= 99 else hor_steps
                            is_done = bool(term[i] or trunc[i])
                            if is_done:
                                won = bool(info["won"][i])
                                q_worlds[k_t][ci_t][w_t] = 1.0 if won else 0.0
                                slot_meta[i] = None
                                free_slots.append(i)
                                continue
                            if tgt_a < 99:
                                if sc_off_v is not None:
                                    st_idx_i = int(np.argmax(obs_buf[i, sc_off_v : sc_off_v + 10]))
                                    ante_s = int(round(float(obs_buf[i, sc_off_v + 10])))
                                    rwon_s = bool(obs_buf[i, sc_off_v + 45] > 0.5)
                                    term_s = st_idx_i == 9
                                    is_shop_s = st_idx_i == 3
                                else:
                                    assert statuses is not None
                                    st_s, ante_s, _, _, _, rwon_s, term_s = statuses[i]
                                    is_shop_s = st_s == "Shop"
                                if rwon_s or ante_s > 8:
                                    q_worlds[k_t][ci_t][w_t] = 1.0
                                    slot_meta[i] = None
                                    free_slots.append(i)
                                    continue
                                if term_s:
                                    q_worlds[k_t][ci_t][w_t] = 0.0
                                    slot_meta[i] = None
                                    free_slots.append(i)
                                    continue
                                if (ante_s >= tgt_a and is_shop_s) or steps_t >= max_vine_steps_t:
                                    pending_leaves.append((k_t, ci_t, w_t, gid_t, obs_buf[i].copy(), o["selection"][i].copy()))
                                    slot_meta[i] = None
                                    free_slots.append(i)
                            elif steps_t >= max_vine_steps_t:
                                pending_leaves.append((k_t, ci_t, w_t, gid_t, obs_buf[i].copy(), o["selection"][i].copy()))
                                slot_meta[i] = None
                                free_slots.append(i)
                        if len(pending_leaves) >= 128:
                            flush_vine_leaves()
                    flush_vine_leaves()

                _eval_vine_tasks(stage1_tasks)

                if self.macro_search_worlds > w1:
                    stage2_tasks: list[tuple[int, int, int, int, int, int, int]] = []
                    for k, gi in enumerate(macro_gi):
                        cands = root_cands[k]
                        if len(cands) <= 1:
                            continue
                        ga = int(greedy_a_np[gi])
                        greedy_ci = next((ci for ci, c in enumerate(cands) if c.action == ga), 0)
                        q1 = [
                            (sum(q_worlds[k][ci].values()) / len(q_worlds[k][ci]))
                            if q_worlds[k][ci]
                            else float(pwin_np[gi])
                            for ci in range(len(cands))
                        ]
                        rivals = [ci for ci in range(len(cands)) if ci != greedy_ci]
                        best_rival_ci = max(rivals, key=lambda ci: (q1[ci], lp_np[gi, cands[ci].action]))
                        if q1[best_rival_ci] < q1[greedy_ci] - 0.02:
                            continue
                        start_ante = int(st_list[gi][1])
                        tgt_ante = self._macro_target_ante(start_ante)
                        gid_i = int(game_ids[gi])
                        did_i = int(decision_ids[gi])
                        for ci in (greedy_ci, best_rival_ci):
                            for w in range(w1, self.macro_search_worlds):
                                ws = _world_seed(gid_i, did_i, w, 777)
                                stage2_tasks.append((k, ci, gi, w, ws, tgt_ante, gid_i))
                    if stage2_tasks:
                        _eval_vine_tasks(stage2_tasks)

            out_results: list[SearchResult] = []
            for k, gi in enumerate(macro_gi):
                cands = root_cands[k]
                ga = int(greedy_a_np[gi])
                greedy_pks = [int(p) for p in g_pk_np[gi] if int(p) >= 0]
                if not cands:
                    p_vec = np.where(mask_np[gi], probs_np[gi], 0.0).astype(np.float32)
                    s_p = float(p_vec.sum())
                    if s_p > 0.0:
                        p_vec /= s_p
                    out_results.append(
                        SearchResult(
                            action=ga,
                            picks=greedy_pks,
                            sel_spec=np.zeros((4,), dtype=np.int32),
                            pick_masks=np.zeros((5,), dtype=np.int32),
                            pi_improved=p_vec,
                            q_root=float(pwin_np[gi]),
                            v_prior=float(pwin_np[gi]),
                            conf=float(probs_np[gi, ga]),
                            used_search=False,
                            overrode_greedy=False,
                            top3_str=_format_top3(probs_np[gi], mask_np[gi]),
                        )
                    )
                    continue

                cand_q = [
                    (sum(q_worlds[k][ci].values()) / len(q_worlds[k][ci]))
                    if q_worlds[k][ci]
                    else float(pwin_np[gi])
                    for ci in range(len(cands))
                ]
                cand_n = [len(q_worlds[k][ci]) for ci in range(len(cands))]
                greedy_ci = next((ci for ci, c in enumerate(cands) if c.action == ga), 0)
                rivals = [ci for ci in range(len(cands)) if ci != greedy_ci]
                best_ci = greedy_ci
                margin_info = "no_rival"
                if rivals:
                    best_rival_ci = max(rivals, key=lambda ci: (cand_n[ci], cand_q[ci], lp_np[gi, cands[ci].action]))
                    shared_w = sorted(set(q_worlds[k][best_rival_ci].keys()) & set(q_worlds[k][greedy_ci].keys()))
                    if len(shared_w) >= 2:
                        diffs = np.array(
                            [q_worlds[k][best_rival_ci][w] - q_worlds[k][greedy_ci][w] for w in shared_w],
                            dtype=np.float64,
                        )
                        mean_diff = float(diffs.mean())
                        se_paired = float(diffs.std(ddof=1) / math.sqrt(len(diffs)))
                        base_margin = self.macro_search_min_margin + (0.01 if cands[best_rival_ci].action == _SKIP_BLIND_ID else 0.0)
                        req_margin = max(base_margin, self.macro_search_se_mult * se_paired)
                        if mean_diff >= req_margin:
                            best_ci = best_rival_ci
                        margin_info = f"d={mean_diff:+.3f} se={se_paired:.3f} req={req_margin:.3f}"
                chosen = cands[best_ci]
                overrode = (chosen.action != ga) or (list(chosen.picks) != greedy_pks)
                if chosen.action != ga:
                    self.overrides += 1

                pi_imp, ca_arr, cq_arr, cp_arr, cv_arr = _build_completed_q_policy(
                    cands,
                    cand_q,
                    mask_np[gi],
                    probs_np[gi],
                    lp_np[gi],
                    float(cand_q[greedy_ci]) if greedy_ci < len(cand_q) else float(pwin_np[gi]),
                    c_scale=self.c_scale,
                    chosen_action=int(chosen.action),
                    greedy_action=ga,
                    prior_mix=max(float(self.lp_prior_mix), 0.04),
                )
                pos_kl = mask_np[gi] & (pi_imp > 1e-12)
                kl_val = (
                    float(np.clip(np.sum(pi_imp[pos_kl].astype(np.float64) * (np.log(pi_imp[pos_kl].astype(np.float64)) - np.maximum(-30.0, lp_np[gi][pos_kl].astype(np.float64)))), 0.0, 20.0))
                    if pos_kl.any()
                    else 0.0
                )
                total_evals = sum(cand_n)
                out_results.append(
                    SearchResult(
                        action=int(chosen.action),
                        picks=list(chosen.picks),
                        sel_spec=np.asarray(chosen.sel_spec, dtype=np.int32),
                        pick_masks=np.asarray(chosen.pick_masks, dtype=np.int32),
                        pi_improved=pi_imp,
                        q_root=float(cand_q[best_ci]),
                        v_prior=float(pwin_np[gi]),
                        conf=float(probs_np[gi, chosen.action]),
                        used_search=True,
                        overrode_greedy=overrode,
                        cand_count=len(cands),
                        worlds_evaluated=total_evals,
                        top3_str=_format_top3(probs_np[gi], mask_np[gi]),
                        note=f"macro_sh(H={'full' if self._macro_target_ante(int(st_list[gi][1])) >= 99 else self.macro_search_horizon_antes},A={len(cands)},W={w1}->{self.macro_search_worlds},{margin_info}) q={cand_q[best_ci]:.3f} (v={pwin_np[gi]:.3f})",
                        kl_prior=kl_val,
                        distill_action=int(chosen.action),
                        distill_picks=list(chosen.picks),
                        distill_sel_spec=np.asarray(chosen.sel_spec, dtype=np.int32),
                        distill_pick_masks=np.asarray(chosen.pick_masks, dtype=np.int32),
                        is_full_search=True,
                        cand_actions=ca_arr,
                        cand_qs=cq_arr,
                        cand_priors=cp_arr,
                        cand_valid=cv_arr,
                    )
                )
            return out_results
        finally:
            if hasattr(self.model, "len_buckets"):
                self.model.len_buckets = prev_buckets


def _build_completed_q_policy(
    cands: Sequence[MacroCandidate],
    cand_q: Sequence[float],
    mask_row: np.ndarray,
    probs_row: np.ndarray,
    lp_row: np.ndarray,
    v_base: float,
    *,
    c_scale: float = 2.0,
    chosen_action: int = -1,
    greedy_action: int = -1,
    prior_mix: float = 0.04,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Builds Completed-Q Gumbel improved policy and fixed-width `(8,)` candidate Q targets."""
    p_prior = np.where(mask_row, probs_row, 0.0).astype(np.float64)
    s_p = float(p_prior.sum())
    if s_p > 0.0:
        p_prior /= s_p
    else:
        p_prior = mask_row.astype(np.float64) / max(1, int(mask_row.sum()))

    q_comp = np.full(mask_row.shape[0], float(v_base), dtype=np.float64)
    ca = np.full(8, -1, dtype=np.int32)
    cq = np.zeros(8, dtype=np.float32)
    cp = np.zeros(8, dtype=np.float32)
    cv = np.zeros(8, dtype=bool)
    seen_a: set[int] = set()
    slot_k = 0
    for c, qv in zip(cands, cand_q):
        aid = int(c.action)
        if 0 <= aid < len(q_comp) and aid not in seen_a:
            seen_a.add(aid)
            q_comp[aid] = float(qv)
            if slot_k < 8:
                ca[slot_k] = aid
                cq[slot_k] = float(qv)
                cp[slot_k] = float(p_prior[aid])
                cv[slot_k] = True
                slot_k += 1

    lp_eff = np.maximum(-30.0, lp_row.astype(np.float64))
    n_legal = max(1, int(mask_row.sum()))
    floor_lp = math.log(max(1e-4, float(prior_mix)) / float(n_legal))
    for aid in seen_a:
        if mask_row[aid] and q_comp[aid] > float(v_base) + 1e-6:
            lp_eff[aid] = max(lp_eff[aid], floor_lp)
    if (
        chosen_action >= 0
        and greedy_action >= 0
        and chosen_action != greedy_action
        and chosen_action < len(mask_row)
        and mask_row[chosen_action]
    ):
        lp_eff[chosen_action] = max(lp_eff[chosen_action], float(lp_eff[greedy_action]))

    logits_imp = np.where(
        mask_row,
        lp_eff + float(c_scale) * 2.5 * (q_comp - float(v_base)),
        -1e9,
    )
    if mask_row.any():
        logits_imp -= float(logits_imp[mask_row].max())
    ex = np.where(mask_row, np.exp(np.clip(logits_imp, -30.0, 0.0)), 0.0)
    s_ex = float(ex.sum())
    pi_imp = (ex / s_ex).astype(np.float32) if s_ex > 0.0 else p_prior.astype(np.float32)
    return pi_imp, ca, cq, cp, cv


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
                joker_filters=bool(getattr(self.model, "joker_filters", False)),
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
                obs_t=x.expand(len(cand_acts), -1),
                pick_fn=self.net.pick_roll,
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
    max_workers: int = 512,
    search_rounds: bool = True,
    search_shops: bool = True,
    shop_beam: bool = False,
    shop_beam_width: int = 6,
    shop_beam_depth: int = 2,
    shop_beam_worlds: int = 4,
    shop_beam_round_gate: bool = False,
    shop_beam_verify_finalists: int = 3,
    shop_beam_verify_worlds: int = 3,
    shop_beam_verify_blinds: int = 1,
    lethal_verb_guard: bool = True,
    gumbel_m: int = 10,
    round_sim_budget: int = 48,
    shop_sim_budget: int = 64,
    shop_horizon_blinds: int = 1,
    shop_kl_tau: float = 0.08,
    shop_kl_top_k: int = 3,
    shop_kl_depth: int = 1,
    shop_conf_thresh: float = 0.80,
    samples: int = 4,
    max_steps: int = 2000,
    reorder_mask: bool = True,
    threads: int = 16,
    amp: bool = True,
    critic_is_pwin: bool = False,
    critic_fold_models: Sequence[Any] | None = None,
    critic_lcb_beta: float = 0.0,
    risk_gate: bool = True,
    lp_prior_mix: float = 0.005,
    q_span_floor: float = 0.0,
    c_scale: float = 2.0,
    min_worlds: int = 4,
    max_final_worlds: int = 8,
    combat_solver: bool = False,
    rollout_combat_solver: bool = False,
    full_combat: bool = False,
    combat_weights: bool = False,
    combat_model: Any | None = None,
    macro_vine_search: bool = False,
    macro_search_max_ante: int = 5,
    macro_search_full_ante: int = 0,
    macro_search_arms: int = 4,
    macro_search_stage1_worlds: int = 8,
    macro_search_worlds: int = 24,
    macro_search_horizon_antes: int = 1,
    macro_search_ent_thresh: float = 1.05,
    macro_search_min_margin: float = 0.06,
    macro_search_se_mult: float = 1.5,
    macro_search_max_per_game: int = 4,
    macro_search_shop_dollars: float = 0.0,
    macro_shop_seq: bool = False,
    macro_seq_depth: int = 3,
    macro_early_blind_ante: int = 0,
    proposer_model: Any | None = None,
    combat_vine_search: bool = False,
    combat_vine_max_ante: int = 3,
    combat_vine_worlds: int = 16,
    combat_vine_only_hard: bool = True,
    combat_vine_min_margin: float = 0.025,
    combat_vine_se_mult: float = 1.5,
    root_recorder: Any | None = None,
) -> dict[str, Any]:
    """High-throughput multiplexed search benchmark over `episodes` full games (15 decks balanced)."""
    t0 = time.perf_counter()
    decks_list = list(decks)
    n_conc = min(max(1, int(batch_games)), int(episodes))
    eff_max_workers = (
        max(int(max_workers), min(2048, max(256, n_conc * max(2, int(macro_search_arms)) * max(2, int(macro_search_stage1_worlds)))))
        if macro_vine_search
        else max(64, int(max_workers))
    )
    eng = BatchedSearchEngine(
        net,
        device,
        max_workers=eff_max_workers,
        threads=threads,
        amp=amp,
        reorder_mask=reorder_mask,
        search_rounds=search_rounds,
        search_shops=search_shops,
        shop_beam=shop_beam,
        shop_beam_width=shop_beam_width,
        shop_beam_depth=shop_beam_depth,
        shop_beam_worlds=shop_beam_worlds,
        shop_beam_round_gate=shop_beam_round_gate,
        shop_beam_verify_finalists=shop_beam_verify_finalists,
        shop_beam_verify_worlds=shop_beam_verify_worlds,
        shop_beam_verify_blinds=shop_beam_verify_blinds,
        lethal_verb_guard=lethal_verb_guard,
        gumbel_m=gumbel_m,
        round_sim_budget=round_sim_budget,
        shop_sim_budget=shop_sim_budget,
        shop_horizon_blinds=shop_horizon_blinds,
        shop_kl_tau=shop_kl_tau,
        shop_kl_top_k=shop_kl_top_k,
        shop_kl_depth=shop_kl_depth,
        shop_conf_thresh=shop_conf_thresh,
        round_samples=samples,
        min_worlds=min_worlds,
        max_final_worlds=max_final_worlds,
        c_scale=c_scale,
        risk_gate=risk_gate,
        use_gumbel_noise=False,
        critic_is_pwin=critic_is_pwin,
        critic_fold_models=critic_fold_models,
        critic_lcb_beta=critic_lcb_beta,
        lp_prior_mix=lp_prior_mix,
        q_span_floor=q_span_floor,
        combat_solver=combat_solver,
        rollout_combat_solver=rollout_combat_solver,
        full_combat=full_combat,
        combat_weights=combat_weights,
        combat_model=combat_model,
        macro_vine_search=macro_vine_search,
        macro_search_max_ante=macro_search_max_ante,
        macro_search_full_ante=macro_search_full_ante,
        macro_search_arms=macro_search_arms,
        macro_search_stage1_worlds=macro_search_stage1_worlds,
        macro_search_worlds=macro_search_worlds,
        macro_search_horizon_antes=macro_search_horizon_antes,
        macro_search_ent_thresh=macro_search_ent_thresh,
        macro_search_min_margin=macro_search_min_margin,
        macro_search_se_mult=macro_search_se_mult,
        macro_search_max_per_game=macro_search_max_per_game,
        macro_search_shop_dollars=macro_search_shop_dollars,
        macro_shop_seq=macro_shop_seq,
        macro_seq_depth=macro_seq_depth,
        macro_early_blind_ante=macro_early_blind_ante,
        proposer_model=proposer_model,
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
        from tqdm import tqdm

        for slot in range(n_conc):
            dk = decks_list[next_gi % len(decks_list)]
            ev = BalatroEnv(
                deck=dk,
                stake=stake,
                max_steps=max_steps,
                endless_ante=8,
                reorder_mask=reorder_mask,
                joker_filters=bool(getattr(net.model, "joker_filters", False)),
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

        running_slots = list(range(n_conc))
        parked_slots: list[int] = []
        pool_cap = eng.macro_vine_pool_cap()
        coalesce_target = min(max(16, n_conc // 2), 32)
        skip_opps = 0
        skip_blinds = 0
        rerolls_tot = 0
        reorders_tot = 0
        generic_play_lethal_misses = 0
        done_games = 0
        wins_live = 0
        cv_searches = 0
        cv_overrides = 0
        cv_vec: BalatroVecEnv | None = None
        cv_cfg = None
        cv_rng = np.random.default_rng(int(seed) + 919_331)
        if combat_vine_search:
            from .combat_vine import CombatVineConfig, evaluate_combat_probes_crn
            cv_cfg = CombatVineConfig(
                max_ante=max(1, int(combat_vine_max_ante)),
                k_worlds=max(2, int(combat_vine_worlds)),
                min_margin=float(combat_vine_min_margin),
                se_mult=float(combat_vine_se_mult),
            )
        tc_off = eng.gmap["tactical_ctx"][0] if "tactical_ctx" in eng.gmap else -1
        sc_off = eng.gmap["scalars"][0] if "scalars" in eng.gmap else -1
        pbar = tqdm(total=episodes, desc=f"Eval Search (S{stake})", unit="game", dynamic_ncols=True)

        def _step_slot(s: int, sres: SearchResult) -> bool:
            nonlocal next_gi, skip_opps, skip_blinds, rerolls_tot, reorders_tot
            nonlocal generic_play_lethal_misses, done_games, wins_live
            dec_ids[s] += 1
            pre_mask = infos[s]["action_mask"]
            pre_lethal = bool(tc_off >= 0 and float(envs[s].obs_buffer[tc_off]) > 0.5)
            if bool(pre_mask[_SKIP_BLIND_ID]) and bool(pre_mask[_SELECT_BLIND_ID]):
                skip_opps += 1
                if sres.action == _SKIP_BLIND_ID:
                    skip_blinds += 1
            if sres.action == _REROLL_ID:
                rerolls_tot += 1
            elif sres.action == _REORDER_ID:
                reorders_tot += 1
            if root_recorder is not None:
                st_pre = envs[s].status()[0]
                if (
                    sres.used_search
                    and sres.is_full_search
                    and sres.cand_actions is not None
                    and sres.cand_valid is not None
                    and int(np.asarray(sres.cand_valid).sum()) >= 2
                    and (st_pre in ("BlindSelect", "Shop") or st_pre.endswith("Pack"))
                ):
                    root_recorder.record_macro_root(game_ids[s], envs[s].full_obs, pre_mask, sres, ep_decks[s])
                elif st_pre == "SelectingHand" and not sres.note.startswith("combat_vine("):
                    root_recorder.maybe_record_combat_anchor(game_ids[s], envs[s].full_obs, pre_mask)
            _, _, term, trunc, inf = envs[s].step((sres.action, sres.picks))
            if pre_lethal and sres.action == _PLAY_ID and int(inf.get("blinds", 0)) == 0:
                generic_play_lethal_misses += 1
            rnd = int(inf.get("round", prev_rounds[s]))
            if rnd > prev_rounds[s]:
                ep_blinds[s] += rnd - prev_rounds[s]
            prev_rounds[s] = rnd

            if term or trunc:
                done_games += 1
                won_f = bool(inf.get("won", False))
                if root_recorder is not None:
                    root_recorder.finish_game(game_ids[s], 1.0 if won_f else 0.0)
                if won_f:
                    wins_live += 1
                dk = ep_decks[s]
                ds = per_deck[dk]
                ds["games"] += 1.0
                ds["wins"] += 1.0 if won_f else 0.0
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
                    return True
                return False
            infos[s] = inf
            return True

        try:
            while running_slots or parked_slots or eng.has_pending_macro_vine():
                prev_done = done_games
                if running_slots:
                    cv_slots: list[int] = []
                    non_cv_slots: list[int] = running_slots
                    if combat_vine_search and cv_cfg is not None:
                        cv_slots = []
                        non_cv_slots = []
                        for s in running_slots:
                            st_s, ante_s, _, _, _, rwon_s, term_s = envs[s].status()
                            if (
                                st_s == "SelectingHand"
                                and not term_s
                                and not rwon_s
                                and int(ante_s) <= int(combat_vine_max_ante)
                                and int(infos[s]["action_mask"].sum()) > 1
                            ):
                                obs_s = envs[s].obs_buffer
                                lethal_s = bool(tc_off >= 0 and float(obs_s[tc_off]) > 0.5)
                                hands_s = float(obs_s[sc_off + 13]) if sc_off >= 0 else 4.0
                                if (not lethal_s) and (
                                    (not combat_vine_only_hard)
                                    or hands_s <= 2.5
                                    or ep_decks[s] in ("b_black", "b_nebula")
                                ):
                                    cv_slots.append(s)
                                    continue
                            non_cv_slots.append(s)
                    next_running: list[int] = []
                    newly_parked: list[int] = []
                    if cv_slots and cv_cfg is not None:
                        if cv_vec is None:
                            cv_n = min(1024, max(128, n_conc * 8))
                            cv_vec = BalatroVecEnv(
                                cv_n,
                                deck=DECKS[0],
                                stake=stake,
                                max_steps=max_steps,
                                endless_ante=8,
                                threads=min(threads, cv_n),
                                seed_start=int(seed) + 717_001,
                                reorder_mask=reorder_mask,
                                joker_filters=bool(getattr(net.model, "joker_filters", False)),
                                obs_hide_face_down=True,
                                disable_softlocks=True,
                            )
                            cv_vec.reset(seeds=cv_rng.integers(1, 2**31 - 1, size=cv_n, dtype=np.uint64))
                        cv_meta = [(int(seed) + game_ids[s], int(envs[s].status()[1]), ep_decks[s]) for s in cv_slots]
                        prev_cv_b = getattr(net.model, "len_buckets", None)
                        try:
                            if hasattr(net.model, "len_buckets"):
                                net.model.len_buckets = 1
                            cv_probes = evaluate_combat_probes_crn(
                                [envs[s] for s in cv_slots],
                                cv_meta,
                                net,
                                device,
                                branch_vec=cv_vec,
                                cfg=cv_cfg,
                                rng=cv_rng,
                                amp=bool(amp and device.type == "cuda"),
                            )
                        finally:
                            if prev_cv_b is not None:
                                net.model.len_buckets = prev_cv_b
                        cv_by_slot: dict[int, Any] = {}
                        if len(cv_probes) == len(cv_slots):
                            for s_c, pr in zip(cv_slots, cv_probes):
                                cv_by_slot[s_c] = pr
                        else:
                            # Some slots had <2 deduplicated arms; fall back to normal search_batch for them.
                            p_obs_idx = 0
                            for s_c in cv_slots:
                                envs[s_c].write_obs()
                                if p_obs_idx < len(cv_probes) and np.array_equal(
                                    cv_probes[p_obs_idx].root_obs[: envs[s_c].obs_buffer.shape[0]],
                                    envs[s_c].obs_buffer.astype(np.float32),
                                ):
                                    cv_by_slot[s_c] = cv_probes[p_obs_idx]
                                    p_obs_idx += 1
                                else:
                                    non_cv_slots.append(s_c)
                        for s_c, pr in cv_by_slot.items():
                            cv_searches += 1
                            if pr.override:
                                cv_overrides += 1
                            if root_recorder is not None:
                                root_recorder.record_combat_probe(game_ids[s_c], pr)
                            pks_c = [int(p) for p in pr.best_picks if int(p) >= 0]
                            sres_c = SearchResult(
                                action=int(pr.best_action),
                                picks=pks_c,
                                sel_spec=pr.best_spec.copy(),
                                pick_masks=pr.best_pick_mask.copy(),
                                pi_improved=np.zeros((1,), dtype=np.float32),
                                q_root=float(pr.q_means[pr.best_idx]),
                                v_prior=float(pr.q_means[0]),
                                conf=1.0,
                                used_search=True,
                                overrode_greedy=bool(pr.override),
                                note=f"combat_vine(K={cv_cfg.k_worlds},d={pr.margin:+.3f},se={pr.se_diff:.3f})",
                            )
                            if _step_slot(s_c, sres_c):
                                next_running.append(s_c)
                    if non_cv_slots:
                        sres_list = eng.search_batch(
                            [envs[s] for s in non_cv_slots],
                            [infos[s] for s in non_cv_slots],
                            [game_ids[s] for s in non_cv_slots],
                            [dec_ids[s] for s in non_cv_slots],
                            defer_macro_vine=bool(macro_vine_search),
                        )
                        for s, sres in zip(non_cv_slots, sres_list):
                            if sres.action < 0:
                                if macro_vine_search:
                                    newly_parked.append(s)
                                else:
                                    parked_slots.append(s)
                            elif _step_slot(s, sres):
                                next_running.append(s)
                    running_slots = next_running
                    if newly_parked:
                        imm = eng.submit_macro_vine_batch(
                            newly_parked,
                            [envs[s] for s in newly_parked],
                            [infos[s] for s in newly_parked],
                            [game_ids[s] for s in newly_parked],
                            [dec_ids[s] for s in newly_parked],
                        )
                        for s_i, sres_i in imm:
                            if _step_slot(s_i, sres_i):
                                running_slots.append(s_i)

                if macro_vine_search and eng.has_pending_macro_vine() and (not running_slots or eng.macro_vine_load() >= pool_cap):
                    n_pump = 32 if not running_slots else 16
                    for s_i, sres_i in eng.step_macro_vine_pool(max_steps=n_pump):
                        if _step_slot(s_i, sres_i):
                            running_slots.append(s_i)
                elif parked_slots and (len(parked_slots) >= coalesce_target or not running_slots):
                    p_res = eng.search_batch(
                        [envs[s] for s in parked_slots],
                        [infos[s] for s in parked_slots],
                        [game_ids[s] for s in parked_slots],
                        [dec_ids[s] for s in parked_slots],
                        defer_macro_vine=False,
                    )
                    for s, sres in zip(parked_slots, p_res):
                        if _step_slot(s, sres):
                            running_slots.append(s)
                    parked_slots = []

                batch_fin = done_games - prev_done
                if batch_fin:
                    pbar.update(batch_fin)
                if batch_fin or macro_vine_search:
                    win_txt = f"{wins_live / done_games:.1%}" if done_games else "--"
                    sps_live = eng.total_rollout_steps / max(1e-3, time.perf_counter() - t0)
                    pbar.set_postfix_str(
                        f"win={win_txt} act={len(running_slots)} mv={len(eng._mv_jobs)} q={eng.macro_vine_load()} sps={sps_live:.0f} ro={reorders_tot}",
                        refresh=False,
                    )
        finally:
            pbar.close()
    finally:
        if cv_vec is not None:
            cv_vec.close()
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
        "searches_round": eng.round_searches + cv_searches,
        "searches_combat_vine": cv_searches,
        "overrides_combat_vine": cv_overrides,
        "searches_shop": eng.shop_searches,
        "searches_shop_beam": eng.shop_beam_searches,
        "shop_beam_nodes": eng.shop_beam_nodes,
        "shop_beam_verifications": eng.shop_beam_verifications,
        "lethal_guard_fixes": eng.lethal_guard_fixes,
        "combat_solver_overrides": eng.combat_solver_overrides,
        "skip_blinds": skip_blinds,
        "skip_opps": skip_opps,
        "skip_rate": skip_blinds / max(1, skip_opps),
        "rerolls_per_game": rerolls_tot / max(1, games),
        "reorders_per_game": reorders_tot / max(1, games),
        "generic_play_lethal_misses": generic_play_lethal_misses,
        "gate_passes": eng.gate_skips,
        "overrides_round": eng.overrides + cv_overrides,
        "searches_endgame": eng.shop_searches,
        "overrides_endgame": 0,
        "elapsed_sec": time.perf_counter() - t0,
        "sec_per_game": (time.perf_counter() - t0) / max(1, games),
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
    shop_beam: bool = False,
    shop_beam_width: int = 6,
    shop_beam_depth: int = 2,
    shop_beam_worlds: int = 4,
    shop_beam_rounds: bool = True,
    shop_beam_verify_finalists: int = 3,
    shop_beam_verify_worlds: int = 3,
    shop_beam_verify_blinds: int = 1,
    lethal_verb_guard: bool = True,
    shop_horizon_blinds: int = 1,
    shop_kl_tau: float = 0.08,
    shop_kl_top_k: int = 3,
    shop_kl_depth: int = 1,
    shop_conf_thresh: float = 0.80,
    min_worlds: int = 4,
    max_final_worlds: int = 8,
    c_scale: float = 2.0,
    lp_prior_mix: float = 0.005,
    risk_gate: bool = True,
    search_rounds: bool = True,
    gumbel_m: int = 10,
    batched: bool = False,
    batch_games: int = 128,
    reorder_mask: bool = True,
    threads: int = 16,
    amp: bool = True,
    critic_is_pwin: bool = False,
    critic_fold_models: Sequence[Any] | None = None,
    critic_lcb_beta: float = 0.0,
    combat_solver: bool = False,
    rollout_combat_solver: bool = False,
    full_combat: bool = False,
    combat_weights: bool = False,
    combat_model: Any | None = None,
    macro_vine_search: bool = False,
    macro_search_max_ante: int = 5,
    macro_search_full_ante: int = 0,
    macro_search_arms: int = 4,
    macro_search_stage1_worlds: int = 8,
    macro_search_worlds: int = 24,
    macro_search_horizon_antes: int = 1,
    macro_search_ent_thresh: float = 1.05,
    macro_search_min_margin: float = 0.06,
    macro_search_se_mult: float = 1.5,
    macro_search_max_per_game: int = 4,
    macro_search_shop_dollars: float = 0.0,
    macro_shop_seq: bool = False,
    macro_seq_depth: int = 3,
    macro_early_blind_ante: int = 0,
    proposer_model: Any | None = None,
    combat_vine_search: bool = False,
    combat_vine_max_ante: int = 3,
    combat_vine_worlds: int = 16,
    combat_vine_only_hard: bool = True,
    combat_vine_min_margin: float = 0.025,
    combat_vine_se_mult: float = 1.5,
    root_recorder: Any | None = None,
) -> dict[str, Any]:
    """Benchmarks lookahead search across `episodes` full games (dispatches batched Gumbel/Shop/Beam/MacroVine when requested)."""
    if shop_beam or shop_search or batched or macro_vine_search or combat_vine_search:
        return evaluate_batched_search(
            net,
            device,
            episodes=episodes,
            stake=stake,
            decks=decks,
            seed=seed,
            batch_games=batch_games,
            search_rounds=bool(shop_beam_rounds) if shop_beam else (False if macro_vine_search else bool(search_rounds)),
            search_shops=bool(shop_search),
            shop_beam=bool(shop_beam),
            shop_beam_width=shop_beam_width,
            shop_beam_depth=shop_beam_depth,
            shop_beam_worlds=shop_beam_worlds,
            shop_beam_round_gate=False,
            shop_beam_verify_finalists=shop_beam_verify_finalists,
            shop_beam_verify_worlds=shop_beam_verify_worlds,
            shop_beam_verify_blinds=shop_beam_verify_blinds,
            lethal_verb_guard=lethal_verb_guard,
            gumbel_m=gumbel_m,
            round_sim_budget=max(32, gate * 3),
            shop_sim_budget=max(32, final * 2),
            shop_horizon_blinds=shop_horizon_blinds,
            shop_kl_tau=shop_kl_tau,
            shop_kl_top_k=shop_kl_top_k,
            shop_kl_depth=shop_kl_depth,
            shop_conf_thresh=shop_conf_thresh,
            min_worlds=min_worlds,
            max_final_worlds=max_final_worlds,
            c_scale=c_scale,
            lp_prior_mix=lp_prior_mix,
            risk_gate=risk_gate,
            samples=min(6, samples),
            reorder_mask=reorder_mask,
            threads=threads,
            amp=amp,
            critic_is_pwin=critic_is_pwin,
            critic_fold_models=critic_fold_models,
            critic_lcb_beta=critic_lcb_beta,
            combat_solver=combat_solver,
            rollout_combat_solver=rollout_combat_solver,
            full_combat=full_combat,
            combat_weights=combat_weights,
            combat_model=combat_model,
            macro_vine_search=macro_vine_search,
            macro_search_max_ante=macro_search_max_ante,
            macro_search_full_ante=macro_search_full_ante,
            macro_search_arms=macro_search_arms,
            macro_search_stage1_worlds=macro_search_stage1_worlds,
            macro_search_worlds=macro_search_worlds,
            macro_search_horizon_antes=macro_search_horizon_antes,
            macro_search_ent_thresh=macro_search_ent_thresh,
            macro_search_min_margin=macro_search_min_margin,
            macro_search_se_mult=macro_search_se_mult,
            macro_search_max_per_game=macro_search_max_per_game,
            macro_search_shop_dollars=macro_search_shop_dollars,
            macro_shop_seq=macro_shop_seq,
            macro_seq_depth=macro_seq_depth,
            macro_early_blind_ante=macro_early_blind_ante,
            proposer_model=proposer_model,
            combat_vine_search=combat_vine_search,
            combat_vine_max_ante=combat_vine_max_ante,
            combat_vine_worlds=combat_vine_worlds,
            combat_vine_only_hard=combat_vine_only_hard,
            combat_vine_min_margin=combat_vine_min_margin,
            combat_vine_se_mult=combat_vine_se_mult,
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
        joker_filters=bool(getattr(net.model, "joker_filters", False)),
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
