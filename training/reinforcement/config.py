"""Configuration dataclasses for Critic Warmup and PPO Reinforcement Learning."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from ..behavior_clone.dataset import DEFAULT_TRAJECTORIES_DIR
from ..models.io import PRESETS
from ..sim.env import DECKS
from ..sim.pool_builder import DEFAULT_POOL_CACHE_DIR

TRAINING_DIR = Path(__file__).resolve().parent.parent

STAKE_NAMES: tuple[str, ...] = (
    "White",
    "Red",
    "Green",
    "Black",
    "Blue",
    "Purple",
    "Orange",
    "Gold",
)

# Default all-stake RL sampling weights (Stakes 1..8, White -> Gold, sum = 100):
# White 1%, Red 2%, Green 3%, Black 5%, Blue 9%, Purple 15%, Orange 25%, Gold 40%.
DEFAULT_STAKE_WEIGHTS: tuple[float, ...] = (1.0, 2.0, 3.0, 5.0, 9.0, 15.0, 25.0, 40.0)


def parse_stake_weights(raw: str | Sequence[float]) -> tuple[float, ...]:
    """Parses 8 non-negative stake weights `(White..Gold)` with positive total."""
    if isinstance(raw, str):
        parts = [float(x.strip()) for x in raw.split(",") if x.strip()]
    else:
        parts = [float(x) for x in raw]
    if len(parts) != 8 or any(w < 0.0 for w in parts) or sum(parts) <= 0.0:
        raise ValueError(f"Expected 8 non-negative stake weights summing > 0, got {raw!r}")
    return tuple(parts)


def default_combo_weights(
    *,
    stake_weights: Sequence[float] = DEFAULT_STAKE_WEIGHTS,
    emphasize_hard_decks: bool = True,
) -> dict[str, list[float]]:
    """Returns `(deck, stake)` weights across all stakes (4x Black, 2.2x Nebula, 1.8x Plasma)."""
    row = [float(w) for w in stake_weights]
    if emphasize_hard_decks:
        return {
            "default": row,
            "b_black": [4.0 * w for w in row],
            "b_nebula": [2.2 * w for w in row],
            "b_anaglyph": [2.2 * w for w in row],
            "b_plasma": [1.8 * w for w in row],
            "b_erratic": [1.5 * w for w in row],
        }
    return {"default": row}


def default_gold_combo_weights(*, emphasize_hard_decks: bool = True) -> dict[str, list[float]]:
    """Returns Gold-only deck weights (legacy helper preserved for callers)."""
    return default_combo_weights(
        stake_weights=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0),
        emphasize_hard_decks=emphasize_hard_decks,
    )


def combo_weight_table(
    combo_weights: dict[str, list[float]],
    *,
    stake_only: int = 0,
) -> list[tuple[tuple[str, int], float]]:
    """Expands per-deck stake weights into a `(deck, stake) -> weight` table (`stake_only=0` keeps all 8 stakes)."""
    default_row = list(combo_weights.get("default", DEFAULT_STAKE_WEIGHTS))
    table: list[tuple[tuple[str, int], float]] = []
    for deck in DECKS:
        row = list(combo_weights.get(deck, default_row))
        for s_idx, w in enumerate(row, 1):
            if stake_only and s_idx != stake_only:
                continue
            if float(w) > 0:
                table.append(((deck, s_idx), float(w)))
    if not table:
        for deck in DECKS:
            table.append(((deck, stake_only or 8), 1.0))
    return table


@dataclass
class CriticWarmupConfig:
    """Configuration for freezing actor weights and warming up `model.v` on GAE returns."""

    name: str = "default"
    weights: str = ""
    trajectories_dir: str = str(DEFAULT_TRAJECTORIES_DIR)
    pool_cache_dir: str = str(DEFAULT_POOL_CACHE_DIR)
    max_pool_runs: int | None = None
    seed: int = 42

    # Rollout environment & hardware saturation (RTX 5090 + Ryzen 7 9800X3D)
    num_envs: int = 1024
    num_steps: int = 64
    env_threads: int = 16
    max_steps: int = 3000
    endless_ante: int = 16
    stake: int = 8
    stake_only: int = 0              # 0 = sample all 8 stakes using `stake_weights`; 1..8 = single stake
    stake_weights: tuple[float, ...] = DEFAULT_STAKE_WEIGHTS
    emphasize_hard_decks: bool = True
    decks: str = ""                  # Optional comma-separated deck allowlist (e.g. "b_black,b_nebula")
    start_frac: float = 0.20
    start_reseed: bool = True
    start_min_ante: int = 1
    start_max_ante: int = 8
    max_points_per_run: int = 16

    # Critic optimization
    updates: int = 80
    ppo_epochs: int = 4
    minibatch_size: int = 4096
    microbatch_size: int = 4096
    lr: float = 5e-4
    lr_min: float = 5e-5
    weight_decay: float = 0.0
    max_grad_norm: float = 0.5
    muon_max_grad_norm: float = 2.0
    adam_max_grad_norm: float = 1.0
    gamma: float = 1.0
    gae_lambda: float = 0.95

    bf16: bool = True
    len_buckets: int = 4
    device: str = "cuda"
    save_every: int = 20


@dataclass
class RLConfig:
    """Configuration matching AnteZero `az_run95` PPO, tuned for RTX 5090 + 9800X3D."""

    name: str = "default"
    weights: str | None = None
    resume: bool = False
    preset: str = "run95"
    seed: int = 0

    # Data & scraped start pool (20% seeded starts with random seeds by default)
    trajectories_dir: str = str(DEFAULT_TRAJECTORIES_DIR)
    pool_cache_dir: str = str(DEFAULT_POOL_CACHE_DIR)
    max_pool_runs: int | None = None
    start_frac: float = 0.20
    start_frac_end: float = 0.0
    start_frac_anneal_updates: int = 20000
    start_reseed: bool = True
    start_min_ante: int = 1
    start_max_ante: int = 8
    max_points_per_run: int = 16

    # Environment setup
    num_envs: int = 1024
    num_steps: int = 64
    env_threads: int = 16
    max_steps: int = 3000
    endless_ante: int = 16
    stake: int = 8                   # Eval benchmark stake (8 = Gold)
    stake_only: int = 0              # 0 = all 8 stakes via `stake_weights`; 1..8 = single stake
    stake_weights: tuple[float, ...] = DEFAULT_STAKE_WEIGHTS
    emphasize_hard_decks: bool = True
    decks: str = ""                  # Optional comma-separated deck allowlist (e.g. "b_black,b_nebula")
    reward_mode: str = "blinds"
    reward_blind: float = 1.0
    reward_blind_end: float = -1.0   # < 0 disables annealing; >= 0 linearly anneals reward_blind -> reward_blind_end
    reward_blind_anneal_updates: int = 0
    reward_win: float = 10.0
    win_log: bool = True
    reward_lose: float = 0.0
    reward_lose_partial: bool = True
    reward_skip_deferred: bool = True
    money_per_reward: float = 15.0
    pwin_mode: bool = False          # Phase 3 convenience preset (P(win) objective + transition guardrails)
    reorder_mask: bool = True
    joker_filters: bool = False
    joker_filter_direct: bool = False
    disable_softlocks: bool = True
    obs_hide_face_down: bool = True

    # Run length & checkpoints
    total_steps: int = 131_072_000   # 2,000 updates of 65,536 steps (set higher via CLI for full multi-day runs)
    save_every: int = 50
    keep_ckpt_every: int = 250
    eval_every: int = 100
    eval_episodes: int = 300
    eval_seed: int = 200_000

    # PPO & optimizer (az_run95 defaults)
    optimizer: str = "muon"
    lr: float | None = None          # Auto: 6e-5 when continuing from --weights, 6e-4 from scratch
    lr_floor: float | None = None    # Auto: 2.5e-5 when continuing from --weights, 5e-5 from scratch
    lr_schedule: str = "exp"
    lr_decay_updates: int = 800
    lr_warmup_updates: int = 0
    shop_preview_lr_mult: float = 1.0
    muon_wd: float = 0.05
    weight_decay: float = 0.0
    embed_adam: bool = True
    embed_freeze_updates: int = 0

    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip: float = 0.2
    clip_high: float = 0.0           # Optional DAPO Clip-Higher upper epsilon (0 = use `clip`)
    epochs: int = 1
    minibatch_size: int = 4096
    microbatch_size: int = 4096
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    muon_max_grad_norm: float = 2.0
    adam_max_grad_norm: float = 1.0

    # Phase 1 / E1 / E3 / Tier 2B: Distributional critic (`hl_gauss` | `hl_gauss_pwin`), cross-fitted folds & aux heads
    critic_type: str = "scalar"      # "scalar" | "hl_gauss" | "hl_gauss_pwin"
    critic_folds: int = 0            # >=2 adds E-fold out-of-fold cross-fitted critic heads
    multi_glob_tokens: bool = False  # Upgrade/run 4-token split global stem
    deck_seal_tokens: bool = False   # Add 4 summary tokens for Gold/Red/Blue/Purple deck seals
    ent_enc: str = "id"              # "id" | "rolemat" declarative entity encoder
    aux_heads: bool = False
    aux_version: int = 1             # 1 = legacy 3-head; 2 = 3-head + masked 7-Ante survival
    aux_coef: float = 0.25
    critic_warmup_updates: int = 0   # Critic+aux-only calibration updates (trunk frozen)
    critic_warmup_lr: float = 0.0    # Optional higher LR during trunk-frozen critic warmup (0 = use lr schedule)

    # Phase E1: Async Full-Episode Stream-Keyed CRN Dr. GRPO + Pool B
    crn_mode: bool = False
    crn_k: int = 4
    crn_batch_steps: int = 131_072
    crn_rloo_weight: float = 0.5
    crn_phase_lambda: float = 0.95
    crn_max_ep_steps: int = 750
    crn_dapo: bool = False           # Zero actor gradient & mask PG on zero-contrast CRN groups
    dapo_drop_zero_frac: float = 0.0 # Dynamic sampling: drop x_blocks on this fraction of zero-contrast CRN groups (0.8-0.9 saves RAM & boosts PG SNR)
    train_phase: str = "all"         # "all" | "macro" (SelectingHand routed to frozen counterpart) | "combat" (non-SelectingHand routed to frozen counterpart)
    frozen_phase_weights: str = ""   # Optional separate checkpoint for the frozen phase counterpart (defaults to --anchor-weights)
    macro_temp: float = 1.0          # Boltzmann temperature on Shop/BlindSelect/Pack steps during CRN rollouts
    dr_grpo: bool = True
    dr_grpo_adv_scale: float = 0.35
    pool_b_frac: float = 0.15

    # Phase E2 / Revamp: Solver-Coupled Co-Training, Fast Guard & On-Policy BU Macro KL
    combat_solver: bool = False
    rollout_combat_solver: bool = False
    full_combat: bool = False
    fast_guard: bool = True
    dynamic_combat_weights: bool = False
    v_mc_blend: float = 0.0
    mask_solver_actor: bool = False
    bu_teacher_weights: str = ""
    bu_kl_coef: float = 0.0
    bu_kl_end: float = 0.0
    bu_kl_anneal_updates: int = 200
    bu_q_filter: bool = False

    # Phase 3: Frozen Phase-2 anchor KL guardrail during shaped -> P(win) reward transition
    anchor_weights: str | None = None
    anchor_kl_coef: float = 0.0
    anchor_kl_end: float = 0.0
    anchor_kl_anneal_updates: int = 0

    # Gradient-share controller (`origin/grad-share-ctl`)
    share_ctl: bool = False
    share_vf_target: float = 0.5
    share_ent_target: float = 0.018
    share_every: int = 8
    share_ema: float = 0.1
    share_max_step: float = 0.05
    share_vf_min: float = 0.05
    share_vf_max: float = 2.0
    share_ent_ctl: bool = False
    share_start: int = 0

    # KL & Entropy controllers from az_run95
    target_kl: float = 0.0012
    kl_start: int = 2000
    kl_high: float = 1.25
    kl_low: float = 0.75
    kl_step: float = 0.03
    kl_min_factor: float = 0.25
    kl_max_factor: float = 1.0
    kl_ema: float = 0.1

    ent_target: float = 0.0
    ent_target_end: float = -1.0
    ent_target_anneal_updates: int = 0
    ent_start: int = 500
    ent_gain: float = 0.1
    ent_ema: float = 0.1
    ent_coef_min: float = 1e-4
    ent_coef_max: float = 0.05
    toggle_cost: float = 0.0
    unneeded_reorder_penalty: float = 0.0
    lethal_generic_play_penalty: float = 0.0
    unblock_skip_prob: float = 0.0
    unblock_joker_filters_prob: float = 0.0
    rc_skip_gate: bool = False
    luch_sell_gate: bool = False
    skip_explore_prob: float = 0.0
    # Temporary annealed mechanic shaping bonuses (applied after dyn_reward, strictly capped inside hl_gauss_pwin)
    mech_bonus_coef: float = 0.0
    mech_bonus_anneal_updates: int = 2500
    mech_bonus_ep_cap: float = 0.03

    bf16: bool = True
    len_buckets: int = 4
    compile_model: bool = False
    compile_mode: str = "default"
    async_collect: bool = False
    allow_resume_mismatch: bool = False
    buf_device: str = ""             # Empty = keep rollout obs on CUDA (fits comfortably in 32GB 5090!)
    pinned_gather: bool = True
    device: str = "cuda"

    def resolved_lr(self) -> tuple[float, float, int]:
        """Chooses warm-start LR when `--weights` is supplied, else AnteZero `baseline_1024x64` LR."""
        has_weights = bool(self.weights)
        lr = float(self.lr if self.lr is not None else (6e-5 if has_weights else 6e-4))
        floor = float(self.lr_floor if self.lr_floor is not None else (2.5e-5 if has_weights else 5e-5))
        warmup = int(self.lr_warmup_updates if self.lr_warmup_updates > 0 else (20 if has_weights else 0))
        return lr, floor, warmup

    def start_frac_at(self, update: int) -> float:
        """Linearly anneals `start_frac` toward `start_frac_end` when `start_frac_anneal_updates > 0`."""
        if self.start_frac_anneal_updates <= 0 or self.start_frac_end < 0:
            return float(self.start_frac)
        t = min(1.0, max(0.0, float(update) / float(self.start_frac_anneal_updates)))
        return float(self.start_frac + t * (self.start_frac_end - self.start_frac))

    def reward_blind_at(self, update: int) -> float:
        """Linearly anneals `reward_blind` toward `reward_blind_end` during Phase 3 transition."""
        if self.reward_blind_anneal_updates <= 0 or self.reward_blind_end < 0.0:
            return float(self.reward_blind)
        t = min(1.0, max(0.0, float(update) / float(self.reward_blind_anneal_updates)))
        return float(self.reward_blind + t * (self.reward_blind_end - self.reward_blind))

    def anchor_kl_at(self, update: int) -> float:
        """Linearly anneals `anchor_kl_coef` toward `anchor_kl_end` over `anchor_kl_anneal_updates`."""
        if self.anchor_kl_coef <= 0.0:
            return 0.0
        if self.anchor_kl_anneal_updates <= 0:
            return float(self.anchor_kl_coef)
        t = min(1.0, max(0.0, float(update) / float(self.anchor_kl_anneal_updates)))
        return max(0.0, float(self.anchor_kl_coef + t * (self.anchor_kl_end - self.anchor_kl_coef)))

    def bu_kl_at(self, update: int) -> float:
        """Linearly anneals `bu_kl_coef` toward `bu_kl_end` over `bu_kl_anneal_updates`."""
        if self.bu_kl_coef <= 0.0 or not self.bu_teacher_weights:
            return 0.0
        if self.bu_kl_anneal_updates <= 0:
            return float(self.bu_kl_coef)
        t = min(1.0, max(0.0, float(update) / float(self.bu_kl_anneal_updates)))
        return max(0.0, float(self.bu_kl_coef + t * (self.bu_kl_end - self.bu_kl_coef)))

    def ent_target_at(self, update: int) -> float:
        """Returns target entropy at `update` (linearly annealed when `ent_target_end >= 0`)."""
        if self.ent_target <= 0.0:
            return 0.0
        if self.ent_target_anneal_updates <= 0 or self.ent_target_end < 0.0:
            return float(self.ent_target)
        t = min(1.0, max(0.0, float(update) / float(self.ent_target_anneal_updates)))
        return float(self.ent_target + t * (self.ent_target_end - self.ent_target))

    def mech_bonus_at(self, update: int) -> float:
        """Linearly anneals `mech_bonus_coef` toward 0.0 over `mech_bonus_anneal_updates`."""
        if self.mech_bonus_coef <= 0.0:
            return 0.0
        if self.mech_bonus_anneal_updates <= 0:
            return float(self.mech_bonus_coef)
        t = min(1.0, max(0.0, float(update) / float(self.mech_bonus_anneal_updates)))
        return max(0.0, float(self.mech_bonus_coef * (1.0 - t)))

    def uses_dynamic_reward_shaping(self) -> bool:
        """True when Python scales Rust blind rewards dynamically mid-run (`reward_blind -> reward_blind_end`)."""
        return bool(
            self.reward_mode == "blinds"
            and self.reward_blind_anneal_updates > 0
            and self.reward_blind_end >= 0.0
            and not self.win_log
            and not self.reward_lose_partial
        )


@dataclass
class ExItConfig:
    """Configuration for Phase 4 Batched Shop + Round Search-Guided Expert Iteration (`ex_it.py`)."""

    name: str = "phase4_exit"
    weights: str = ""
    run_root: str = ""               # Optional override base dir (defaults to training/{weights,metrics})
    resume: bool = False
    preset: str = "run95"
    seed: int = 0

    # Curriculum / deck sampling for self-play search games
    stake: int = 8
    stake_only: int = 8
    stake_weights: tuple[float, ...] = DEFAULT_STAKE_WEIGHTS
    emphasize_hard_decks: bool = True
    decks: str = ""                  # Optional comma-separated deck allowlist (e.g. "b_black,b_nebula")

    # Outer loop cycles
    cycles: int = 10
    games_per_cycle: int = 512
    concurrent_games: int = 256
    max_search_workers: int = 2048
    max_steps_per_game: int = 3000

    # Cross-game Gumbel Top-K Sequential Halving & Value-Bootstrapped Shop Search / Stage D Beam Search
    search_rounds: bool = True
    search_shops: bool = True
    combat_solver: bool = False
    rollout_combat_solver: bool = False
    full_combat: bool = False
    dynamic_combat_weights: bool = False
    v_mc_blend: float = 0.0
    shop_beam: bool = False
    shop_beam_width: int = 6
    shop_beam_depth: int = 2
    shop_beam_worlds: int = 4
    shop_beam_verify_finalists: int = 0
    shop_beam_verify_worlds: int = 6
    shop_beam_verify_blinds: int = 1
    lethal_verb_guard: bool = True
    student_preset: str = ""         # Optional larger student preset (e.g. "d512") for replay distillation
    distill_replay: str = ""         # Optional replay.pt path for standalone distillation into student_preset
    shop_preview_lr_mult: float = 1.0
    gumbel_m: int = 10
    round_sim_budget: int = 48
    shop_sim_budget: int = 48
    shop_horizon_blinds: int = 1
    shop_kl_tau: float = 0.08
    shop_kl_top_k: int = 3
    shop_kl_depth: int = 1
    shop_conf_thresh: float = 0.80
    mask_solver_actor: bool = True
    critic_fold_weights: str = ""
    critic_weights: str = ""
    critic_blend: float = 1.0
    critic_lcb_beta: float = 0.0
    combat_weights: str = ""
    playout_cap_p: float = 1.0
    macro_explore_prob: float = 0.0
    round_samples: int = 4
    min_worlds: int = 4
    max_final_worlds: int = 8
    round_max_steps: int = 32
    shop_max_steps: int = 110
    c_visit: float = 50.0
    c_scale: float = 2.0
    risk_gate_during_selfplay: bool = True
    value_source: str = "auto"
    lp_prior_mix: float = 0.005
    q_span_floor: float = 0.0

    # Replay dataset & prioritized distillation
    replay_capacity: int = 250_000
    replay_alpha: float = 0.3
    replay_beta: float = 0.4
    override_frac: float = 0.0
    full_search_frac: float = 0.0
    replay_save: bool = True
    min_replay_to_train: int = 4096

    distill_steps_per_cycle: int = 50
    batch_size: int = 2048
    microbatch_size: int = 512
    optimizer: str = "muon"
    lr: float = 2e-6
    lr_floor: float = 1e-6
    muon_wd: float = 0.05
    weight_decay: float = 0.0
    embed_adam: bool = True
    max_grad_norm: float = 0.5
    muon_max_grad_norm: float = 2.0
    adam_max_grad_norm: float = 1.0

    pick_weight: float = 1.0
    value_weight: float = 0.10
    aux_coef: float = 0.10
    ent_reg: float = 0.002
    distill_anchor_kl: float = 1.5
    distill_rollback_drop: float = 0.03
    macro_only_actor: bool = False
    sted_coef: float = 0.0
    sted_margin: float = 0.04
    ema_decay: float = 0.0
    critic_only: bool = False

    # Interleaved short on-policy P(win) PPO fine-tuning between distillation cycles
    ppo_updates_per_cycle: int = 12
    ppo_num_envs: int = 512
    ppo_num_steps: int = 64
    ppo_minibatch_size: int = 4096
    ppo_microbatch_size: int = 1024
    ppo_lr: float = 1.5e-5
    ppo_gae_lambda: float = 0.98
    ppo_anchor_kl: float = 0.05
    share_ctl: bool = True

    critic_type: str | None = None
    critic_folds: int | None = None
    aux_heads: bool = True
    aux_version: int | None = None
    env_threads: int = 16
    reorder_mask: bool = True
    disable_softlocks: bool = True
    obs_hide_face_down: bool = True
    bf16: bool = True
    len_buckets: int = 4
    compile_model: bool = False
    device: str = "cuda"

    # Stage 3 Macro-Vine SE-Gated Search
    macro_vine_search: bool = False
    macro_search_max_ante: int = 5
    macro_search_full_ante: int = 0
    macro_search_arms: int = 4
    macro_search_stage1_worlds: int = 8
    macro_search_worlds: int = 32
    macro_search_horizon_antes: int = 1
    macro_search_ent_thresh: float = 0.70
    macro_search_min_margin: float = 0.03
    macro_search_se_mult: float = 1.0
    macro_search_max_per_game: int = 12
    macro_search_shop_dollars: float = 0.0
    macro_shop_seq: bool = False
    macro_seq_depth: int = 3
    macro_early_blind_ante: int = 0
    proposer_weights: str = ""
    macro_lora_rank: int = 0

    # Evaluation & checkpointing
    eval_every_cycles: int = 1
    eval_episodes: int = 300
    eval_seed: int = 200_000
