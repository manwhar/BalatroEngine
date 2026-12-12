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

from ..models import hand_select as HS
from ..models.tactical import PLAY_HAND_ACTION_NAMES
from ..sim.env import ACTION_INDEX, ACTIONS, BalatroEnv, BalatroVecEnv, DECKS, IDS
from .combat_weights import CombatWeightsEstimator, compute_combat_weights_batch, predict_pwin_tensor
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
from .utility_swap import apply_blueprint_utility_swap_batch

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
        "tag_d_six",
        "tag_orbital",
        "tag_rare",
        "tag_polychrome",
        "tag_holo",
        "tag_foil",
        "tag_double",
        "tag_economy",
    )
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
) -> torch.Tensor:
    """Batched GPU evaluation of `P(win)` on non-terminal leaf states."""
    return predict_pwin_tensor(
        model,
        obs_t,
        amp=amp,
        value_source=value_source,
        critic_is_pwin=critic_is_pwin,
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
        combat_solver: bool = False,
        full_combat: bool = False,
        combat_weights: bool = False,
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
        self.combat_solver = bool(combat_solver or full_combat)
        self.full_combat = bool(full_combat)
        self.combat_weights = bool(combat_weights)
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
    def _should_trigger_shop_beam(
        st_name: str,
        mask_np: np.ndarray,
        conf: float,
        obs_row: np.ndarray | None,
        gmap: dict[str, tuple[int, int, int]] | None,
        *,
        allow_bs_skip: bool = False,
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
                    if tag_id in _STRONG_SKIP_TAG_IDS or (p_clear_boss < 0.85) or (p_clear_next < 0.85):
                        return True
                elif conf < 0.85:
                    return True
            if bool(mask_np[_REORDER_ID]) and has_utility_reorder_opp(obs_row, gmap):
                return True
        return False

    @staticmethod
    def _reorder_justified(obs_row: np.ndarray, gmap: dict[str, tuple[int, int, int]]) -> bool:
        """True only when structural joker order is suboptimal or copy/at-blind utility reorder applies."""
        if "shop_cap_ctx" in gmap:
            sp_off = gmap["shop_cap_ctx"][0]
            if float(obs_row[sp_off]) > 0.5 and float(obs_row[sp_off + 15]) > 0.5:
                return True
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
        obs_row: np.ndarray | None = None,
        gmap: dict[str, tuple[int, int, int]] | None = None,
    ) -> str | None:
        """Returns `'round'`, `'shop'`, `'shop_beam'`, or `None` if state should run greedy directly."""
        if is_term or run_won:
            return None
        legal_n = int(mask_np.sum())
        if legal_n <= 1:
            return None
        if st_name == "SelectingHand" and search_rounds:
            if shop_beam and shop_beam_round_gate and obs_row is not None and gmap is not None:
                # Targeted round lookahead ONLY when no guaranteed lethal is available AND hands_left <= 2
                tc_off = gmap["tactical_ctx"][0] if "tactical_ctx" in gmap else -1
                sc_off = gmap["scalars"][0] if "scalars" in gmap else -1
                lethal_avail = bool(tc_off >= 0 and float(obs_row[tc_off]) > 0.5)
                hands_left = float(obs_row[sc_off + 13]) if sc_off >= 0 else 4.0
                if lethal_avail or hands_left > 2.5:
                    return None
            return "round"
        if shop_beam:
            if st_name in ("Shop", "Pack", "BlindSelect") and BatchedSearchEngine._should_trigger_shop_beam(
                st_name, mask_np, conf, obs_row, gmap, allow_bs_skip=allow_bs_skip
            ):
                return "shop_beam"
            return None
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
                    if self._weights_est is not None:
                        inv_m = np.zeros(cap, dtype=bool)
                        inv_m[np.asarray(load_idx, dtype=np.int64)] = True
                        self._weights_est.invalidate(inv_m)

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
                    if self.combat_solver:
                        act_u8 = np.zeros(cap, dtype=np.uint8)
                        act_u8[c_arr] = 1
                        w_np = (
                            self._weights_est.get_weights(
                                vec.obs_buffer,
                                vec._sel,
                                active_mask=(act_u8 > 0),
                            )
                            if self._weights_est is not None
                            else None
                        )
                        vec.apply_combat_solver(
                            a_np,
                            pk_np,
                            act_u8,
                            full_combat=self.full_combat,
                            weights=w_np,
                        )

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
        if self.shop_beam:
            apply_blueprint_utility_swap_batch(raw_np, mask_np, greedy_a_np, g_pk_np, self.gmap)

        # Classify games: bypass vs round search vs flat shop search vs Stage D intra-shop beam search
        st_list = [envs[i].status() for i in range(bsz)]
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

        for i in range(bsz):
            st_name, _, _, _, _, run_won, is_term = st_list[i]
            ga = int(greedy_a_np[i])

            # Phase E2 Full-Combat Oracle bypass: solve SelectingHand combat deterministically via Rust oracle
            if self.combat_solver and self.full_combat and st_name == "SelectingHand" and not is_term and not run_won:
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
                        if (hands_left <= 1.5 and not conflict) or (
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
                conf=float(probs_np[i, ga]),
                obs_row=raw_np[i],
                gmap=self.gmap,
            )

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
            elif mode == "shop_beam":
                beam_gi.append(i)
            else:
                search_gi.append(i)
                search_modes.append(mode)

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

        if not search_gi:
            if self.combat_solver:
                for i in range(bsz):
                    r = results[i]
                    if r is None or r.solver_controlled:
                        continue
                    sdec = envs[i].solve_combat(r.action, r.picks, full_combat=self.full_combat, weights=w_map.get(i))
                    if sdec is not None:
                        s_act, s_pks_t, _ = sdec
                        s_pks = [int(p) for p in s_pks_t if int(p) >= 0]
                        if (int(s_act) != r.action) or (s_pks != r.picks):
                            r.action = int(s_act)
                            r.picks = s_pks
                            r.overrode_greedy = True
                            r.solver_controlled = True
                            self.combat_solver_overrides += 1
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

        if self.combat_solver:
            for i in range(bsz):
                r = results[i]
                if r is None or r.solver_controlled:
                    continue
                sdec = envs[i].solve_combat(r.action, r.picks, full_combat=self.full_combat, weights=w_map.get(i))
                if sdec is not None:
                    s_act, s_pks_t, _ = sdec
                    s_pks = [int(p) for p in s_pks_t if int(p) >= 0]
                    if (int(s_act) != r.action) or (s_pks != r.picks):
                        r.action = int(s_act)
                        r.picks = s_pks
                        r.overrode_greedy = True
                        r.solver_controlled = True
                        self.combat_solver_overrides += 1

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

        allow_reorder = BatchedSearchEngine._reorder_justified(obs_row, gmap)
        if greedy_a is not None and (int(greedy_a) != _REORDER_ID or allow_reorder):
            add(int(greedy_a))

        order = legal[np.argsort(-lp_1d[legal])]
        cap = beam_width if is_root else max(3, min(4, beam_width))
        for aid_np in order:
            aid = int(aid_np)
            if aid == _REORDER_ID and not allow_reorder:
                continue
            add(aid)
            if len(selected) >= cap:
                break

        # Always compare against baseline shop exit (`END_SHOP`), Reroll (when affordable), and BlindSelect (`SELECT`/`SKIP`).
        if bool(mask_1d[_END_SHOP_ID]):
            add(_END_SHOP_ID)
            if is_root and bool(mask_1d[_REROLL_ID]):
                sc_off = gmap["scalars"][0] if "scalars" in gmap else -1
                if sc_off < 0 or float(obs_row[sc_off + 12]) >= 8.0:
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
        if bool(mask_1d[_SELECT_BLIND_ID]):
            add(_SELECT_BLIND_ID)
        if bool(mask_1d[_SKIP_BLIND_ID]):
            add(_SKIP_BLIND_ID)

        # Explicitly include 1-2 SELL_JOKER candidates at root when slots are tight or cash is short so Sell->Buy is discovered.
        if is_root and bool(mask_1d[_END_SHOP_ID]):
            legal_sells = [aid for aid in _SELL_JOKER_IDS if bool(mask_1d[aid])]
            if legal_sells:
                sc_off = gmap["scalars"][0] if "scalars" in gmap else -1
                dollars = float(obs_row[sc_off + 12]) if sc_off >= 0 else 0.0
                jokers_free = 1.0
                if "shop_cap_ctx" in gmap:
                    jokers_free = float(obs_row[gmap["shop_cap_ctx"][0] + 14])
                need_slot_or_cash = (jokers_free <= 0.05) or (dollars < 10.0)
                if need_slot_or_cash:
                    # Prefer jokers with smallest negative sell impact (highest gain in joker_preview), tie-breaking by lp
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
                            ws = (
                                _world_seed(game_ids[gi], decision_ids[gi], w, depth * 31 + aid * 7 + root_ci)
                                if is_stoch
                                else None
                            )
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
                    if need_next_expand:
                        c_mask = np.stack([eval_envs[i].action_masks() for i in alive_idxs], axis=0)
                        cmask_t = torch.from_numpy(c_mask).to(self.device)
                        with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                            c_logits, c_val_t, c_hand_h, c_glob_h, c_hand_info, c_joker_h = self.model(cx_t, extra=True)
                            c_lp_a, _ = self.model.action_dist(c_logits, c_glob_h, cmask_t)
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
                        ).float().cpu().numpy()
                        c_mask = None
                        c_lp_np = None

                    sp_cap_off = self.gmap["shop_cap_ctx"][0] if "shop_cap_ctx" in self.gmap else -1
                    for loc_i, idx in enumerate(alive_idxs):
                        pv = float(c_pwin_np[loc_i])
                        # Gentle Rust BuildPreview tie-breaker (`cap_next` + `cap_boss` clear prob)
                        if sp_cap_off >= 0 and float(c_raw[loc_i, sp_cap_off]) > 0.5:
                            p_clr = 0.5 * (float(c_raw[loc_i, sp_cap_off + 3]) + float(c_raw[loc_i, sp_cap_off + 6]))
                            pv = min(1.0, pv + 0.02 * p_clr)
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
                    horizon_b = 2 if is_bs_skip else self.shop_beam_verify_blinds
                    for ci in finalists:
                        cand = cands[ci]
                        for w in range(self.shop_beam_verify_worlds):
                            ws = _world_seed(game_ids[gi], decision_ids[gi], w, 991 + ci)
                            verify_tasks.append(
                                _RolloutTask(
                                    game_slot=k,
                                    cand_idx=ci,
                                    action=cand.action,
                                    picks=cand.picks,
                                    world_idx=w,
                                    world_seed=ws,
                                    mode="shop",
                                    max_steps=48,
                                    shop_horizon_blinds=horizon_b,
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
    max_workers: int = 1024,
    search_rounds: bool = True,
    search_shops: bool = True,
    shop_beam: bool = False,
    shop_beam_width: int = 6,
    shop_beam_depth: int = 2,
    shop_beam_worlds: int = 4,
    shop_beam_round_gate: bool = True,
    shop_beam_verify_finalists: int = 3,
    shop_beam_verify_worlds: int = 3,
    shop_beam_verify_blinds: int = 1,
    lethal_verb_guard: bool = True,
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
    combat_solver: bool = False,
    full_combat: bool = False,
    combat_weights: bool = False,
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
        round_samples=samples,
        min_worlds=min_worlds,
        c_scale=c_scale,
        risk_gate=True,
        use_gumbel_noise=False,
        critic_is_pwin=critic_is_pwin,
        lp_prior_mix=lp_prior_mix,
        q_span_floor=q_span_floor,
        combat_solver=combat_solver,
        full_combat=full_combat,
        combat_weights=combat_weights,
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
        skip_opps = 0
        skip_blinds = 0
        rerolls_tot = 0
        reorders_tot = 0
        generic_play_lethal_misses = 0
        tc_off = eng.gmap["tactical_ctx"][0] if "tactical_ctx" in eng.gmap else -1
        while active_slots:
            sub_envs = [envs[s] for s in active_slots]
            sub_infs = [infos[s] for s in active_slots]
            sub_gids = [game_ids[s] for s in active_slots]
            sub_dids = [dec_ids[s] for s in active_slots]

            sres_list = eng.search_batch(sub_envs, sub_infs, sub_gids, sub_dids)
            next_active: list[int] = []
            for s, sres in zip(active_slots, sres_list):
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
                _, _, term, trunc, inf = envs[s].step((sres.action, sres.picks))
                if pre_lethal and sres.action == _PLAY_ID and int(inf.get("blinds", 0)) == 0:
                    generic_play_lethal_misses += 1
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
        "overrides_round": eng.overrides,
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
    shop_horizon_blinds: int = 2,
    gumbel_m: int = 10,
    batched: bool = False,
    batch_games: int = 128,
    reorder_mask: bool = True,
    threads: int = 16,
    amp: bool = True,
    critic_is_pwin: bool = False,
    combat_solver: bool = False,
    full_combat: bool = False,
    combat_weights: bool = False,
) -> dict[str, Any]:
    """Benchmarks lookahead search across `episodes` full games (dispatches batched Gumbel/Shop/Beam when requested)."""
    if shop_beam or shop_search or batched:
        return evaluate_batched_search(
            net,
            device,
            episodes=episodes,
            stake=stake,
            decks=decks,
            seed=seed,
            batch_games=batch_games,
            search_rounds=bool(shop_beam_rounds) if shop_beam else True,
            search_shops=bool(shop_search),
            shop_beam=bool(shop_beam),
            shop_beam_width=shop_beam_width,
            shop_beam_depth=shop_beam_depth,
            shop_beam_worlds=shop_beam_worlds,
            shop_beam_round_gate=True,
            shop_beam_verify_finalists=shop_beam_verify_finalists,
            shop_beam_verify_worlds=shop_beam_verify_worlds,
            shop_beam_verify_blinds=shop_beam_verify_blinds,
            lethal_verb_guard=lethal_verb_guard,
            gumbel_m=gumbel_m,
            round_sim_budget=max(32, gate * 3),
            shop_sim_budget=max(48, final * 2),
            shop_horizon_blinds=shop_horizon_blinds,
            samples=min(6, samples),
            reorder_mask=reorder_mask,
            threads=threads,
            amp=amp,
            critic_is_pwin=critic_is_pwin,
            combat_solver=combat_solver,
            full_combat=full_combat,
            combat_weights=combat_weights,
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
