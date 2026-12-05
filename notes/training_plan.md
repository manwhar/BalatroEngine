# Balatro Engine — Superhuman RL & Search Training Plan

**Goal:** Progress from our current `d384 × 8` PPO baseline (~12–17% greedy Gold Stake) to **~35–42% (AnteZero parity)** via pure-Gold PPO + `Run95RoundSearch`, and then **~95–99%+ Gold Stake win rate** (near-optimal play across all 15 decks) via distributional critics, neuro-symbolic tactical previews, win-probability objectives, batched shop+round Expert Iteration, and hard-seed hindsight mining.

> [!NOTE]
> All Phase 1–5 changes preserve or safely migrate weights via zero-padded input projections so you never throw away hundreds of millions of RL steps.

---

## 1. Current Baseline & Live Status (`rl_run1` → `rl_run2`)

### Baseline `rl_run1` Benchmark (`473.8M` total steps / Update `7,230`)
Evaluated on **1,500 fixed Gold Stake seeds** (100 games × 15 decks) using `training/weights/rl_rl_run1/best.pt`:
- **Greedy Gold Stake Win Rate:** **12.33%** (`185 / 1,500`, 95% CI `[10.76%, 14.09%]`), Mean Ante `5.43`, Mean Blinds `16.50`.
- **Standout strengths:** `b_yellow` `22%`, `b_blue` `16%`, `b_plasma` **`16%`**, `b_black` **`14%`** (already matching/beating AnteZero `az_run95` on the two hardest decks because `emphasize_hard_decks=True` weighted them 2×).
- **Main bottlenecks discovered in `rl_run1`:**
  1. **LR throttle:** Warm-starting dropped auto-LR to `5e-5 → 1e-5`, holding `rl_run1` at **`1.23e-5`** after update 1,500 (~3× slower than `az_run95`'s mid-run pace).
  2. **60% non-Gold waste:** `stake_weights` spent 60% of fresh games on White–Orange stakes (~150M effective Gold Stake steps vs. AnteZero `az_run95`'s 780M–1.3B pure-Gold steps).
  3. **`REORDER_JOKERS` bloat:** Consumed **`29.43%`** of all steps (`84.9` reorders/game, including `1,753` completely dead reorders in `State::RoundEval`), lengthening GAE horizons and inflating entropy.
  4. **Critic gradient dominance:** `grad_norm ≈ 17.9–19.6` clipped to `0.5`, where value loss (`vf_coef = 0.5`) generated 3–4× larger trunk gradients than policy loss.
  5. **Mid-game scaling ceiling:** 50.0% of all losses happened at **Ante 5 (`31.8%`)** and **Ante 6 (`18.2%`)** (`max_hand_level = 4.20`, `deck_size = 52.6` vs. `16.5` and `67.5` on wins), `0.00%` blind skipping, and `16.2%` of losses holding `>= $20` unspent.

### Upgrades Live in `rl_run2` (All Verified & Deployed)
- **Four-Fingers `PLAY_STRAIGHT_FLUSH` fix** (`training/models/hand_select.py`): Fixed `HandMasker` so split 4-card Straight + 4-card Flush hands complete without empty-mask truncation loops.
- **Rust simulator upgrades** (`training/reinforcement/antezero_sim_rs/`):
  - Ported AnteZero PR #19 (`sim-speed` idle frame/event skipping) and PR #20 (`sim-sort-speed` single-move shuffle/sort).
  - Ported PR #21 (`reorder_mask=True`, `order_role.rs`, `order_mask.rs`), removed `State::RoundEval` from `can_reorder_state`, and fixed `jokers_reordered` reopening. Cut `REORDER_JOKERS` share from `29.43% → ~8.8–11.6%` with zero illegals.
  - Added `clone_env`, `write_obs`, `status`, `load_from_envs`, and `game_statuses` while keeping `OBS_SIZE == 8282` and `N_ACTIONS == 152`.
- **Gradient-share controller** (`training/reinforcement/ppo.py`, `schedules.py`, `config.py`): `--share-ctl` dynamically adapts `vf_coef` so critic trunk gradients match `share_vf_target × |grad(pg)|`.
- **Fixed-seed evaluation & `best.pt` fix** (`training/reinforcement/train.py`, `eval.py`): Locked periodic eval to `eval_seed = 200_000` (300 games = 20/deck) and fixed `best.pt` scoring so it tracks fixed-seed `eval_greedy_win` monotonically.
- **Checkpoint soup utility** (`training/reinforcement/soup.py`) + **Determinized lookahead** (`Run95RoundSearch` in `training/reinforcement/search.py`, wired into `eval.py` and `training/live_play.py`).

### Live `rl_run2` Trajectory (`PID 26124`, Update `1,277` / `83.7M` Steps)
| Checkpoint / Step | Greedy Gold Win% (300 fixed games) | Mean Ante | Sampled Gold Win% | Pool Win% | `act_jmove_share` | `vf_coef` (`share_ctl`) |
|---|---:|---:|---:|---:|---:|---:|
| `u100` (`6.6M`) | `12.00%` | `5.32` | `9.20%` | — | `10.8%` | `0.0446` |
| `u600` (`39.3M`) | `14.00%` | `5.45` | `12.20%` | — | `11.9%` | `0.0427` |
| `u1,100` (`72.1M`) | **`16.67%`** | **`5.59`** | `12.30%` | — | `10.8%` | `0.0369` |
| `u1,277` (`83.7M`) | `16.00%` (u1.2k) | `5.57` | **`13.15%–14.17%`** | **`35.30%`** | `11.6%` | `0.0394` |

### Immediate Step Before Phase 1: Finish & Polish `rl_run2`
Let `rl_run2` train to **~600M–1.0B steps** (10–18 hours), expecting **~28–32% greedy Gold Stake**. Once it flattens:
1. Run a **50M–100M-step low-LR endgame polish** (`--lr 1e-5 --lr-floor 1e-5 --start-frac 0.05 --start-frac-end 0.0`) or average the last 5 checkpoints via `soup.py` (target: **~33–36% greedy instinct**, **~38–42%+ with `Run95RoundSearch`**).
2. Benchmark with a full **1,500-game fixed eval** (`eval.py --episodes 1500 --reorder-mask --greedy-only`) to record per-deck baselines before upgrading architecture.

---

## 2. Why Pure Model-Free PPO Plateaus (~35–50%)

Model-free PPO with `gae_lambda = 0.95` faces four structural walls in Balatro:
1. **Credit-Assignment Horizon Decay:** An Ante 1 economy joker or Ante 2 `Hanged Man` decides whether the run clears Ante 8 **150+ decisions later**. Under GAE, advantages decay exponentially ($0.95^{60} \approx 0.046$), making long-term EV decisions nearly invisible compared to immediate hand scores.
2. **Shaped Reward Distortion:** `reward_blind = 1.0` rewards squeezing out a desperate Ante 5–6 clear using weak flat-mult jokers instead of taking a short-term-risky econ/scaling line (`Mail-In Rebate`, `Vagabond`, `Campfire`, saving `$25` for interest) that turns a `5%` win into a `60%` win.
3. **Neural Arithmetic Bottleneck:** Expecting attention layers to internally approximate exact `chips × mult × xMult`, card-enhancement retriggers, and hypergeometric draw odds wastes capacity on math the Rust engine can compute in microseconds.
4. **Rare Synergy Exploration:** Multi-piece combinations (`Baron + Mime + Steel Kings`, `Idol + deck-thinning`, `Bloodstone + Oops! All 6s`, `Perkeo + Observatory`) are too sparse for entropy exploration alone to discover consistently across shops.

---

## 3. Five-Phase Game Plan to ~95–99%+ Gold Stake

> [!IMPORTANT]
> **Dependency order matters:** Search needs a calibrated value head (Phase 1); tactical solver features make rollouts accurate & fast (Phase 2); `0/1` `P(win)` RL needs `>= 40%` baseline win rate to avoid sparse-reward collapse (Phase 3); shop+round Expert Iteration exploits Phases 1–3 to break the PPO horizon (Phase 4); hard-seed mining solves the remaining 1–10% failure tail (Phase 5).

---

### Phase 1 — Complete State Representation + Distributional Value Head
**Target Gold Stake Greedy Win Rate:** `~35% → ~45–50%`  
**When to build:** Ready to implement cleanly in parallel while `rl_run2` runs, then warm-start from `rl_run2/best.pt`.

#### 1A. Rust Observation Upgrades (`antezero_sim_rs/sim/src/balatro/obs.rs`)
Currently `deck` tokens truncate at 120 cards and miss aggregate full-deck/remaining-deck distributions and explicit boss/pace signals. Add a compact `extra_stats` group:
1. **`deck_stats` (`2 × 103 = 206` floats, ported from `namecallfilter/antezero` `origin/backbones`):**
   - Full-deck AND remaining draw-pile counts for: `4 suits × 13 ranks`, enhancements (Mult, Bonus, Wild, Glass, Steel, Stone, Gold, Lucky), editions (Foil, Holo, Polychrome), seals (Gold, Red, Blue, Purple), enhancement × suit, summed permanent bonus chips, and total face cards.
   - Unlocks accurate play for `Erosion`, `Blue Joker`, `Driver's License`, `Steel/Stone Joker`, `Cloud 9`, `Vampire`, `Idol`, `Castle`, and `Mail-In Rebate`.
2. **Ante Pace & Survival Margin (`pace_stats`, ~8 floats):**
   - Ratio of `(hands_left × max_recent_hand_score) / blind_chips`, remaining blind-to-Ante-Boss growth factor, and `round_eval` interest headroom (`min(dollars, interest_cap) // 5`).
3. **Proactive Boss Threat Features (`boss_threat`, ~16 floats):**
   - Computed **from Blind 1 of every Ante** (`Small` and `Big` blinds), not just during the Boss round: fraction of full deck debuffed by the upcoming Ante boss (`The Club`, `The Goad`, `The Head`, `The Window`, `The Plant`, `The Pillar`), whether face-down rules trigger (`The Mark`, `The Wheel`, `The Fish`, `The House`), and whether build relies on a single repeated hand (`The Eye`, `The Mouth`).
4. **Explicit `jokers_reordered` Flag (1 float):**
   - Tells the policy directly whether `REORDER_JOKERS` has already been consumed since the last action (`TODO.md` §7).

#### 1B. Zero-Padded Warm-Start Compatibility (`training/models/io.py`, `policy.py`, `optim.py`)
- Update `load_checkpoint` / `Policy.load_state_dict` (following AnteZero's `Load mismatch` padding pattern) to **zero-pad new input linear projection columns** whenever `obs_dim` grows (`8282 → ~8520`), preserving 100% of `rl_run2`'s learned transformer weights (`d384 × 8`).
- Run a brief **Critic Re-Calibration** (`10–20M` steps with actor frozen or low LR `1e-5`, `--kl-start 0`) before unfreezing full PPO.

#### 1C. Distributional Value Head (`HL-Gauss` / Categorical) + Auxiliary Heads
- Replace the scalar MSE critic (`model.v`) with an **HL-Gauss categorical value distribution** over `B = 64` bins spanning `[0, max_return]` (eliminates critic gradient spikes on high-variance `log10(chips)` winning hands without needing brittle return clipping).
- Add lightweight **auxiliary prediction heads** on `glob_h`:
  - `p_win_ante`: binary cross-entropy predicting whether the run clears the current Ante's Boss.
  - `p_win_run`: binary cross-entropy predicting Ante-8 victory (`P(win)`), giving us a calibrated win-probability estimator *before* switching the RL reward away from shaped blinds!
  - `exp_dollars_next`: smooth L1 predicting end-of-ante `$` to sharpen economy awareness (`Gold`, `Hermit`, `Temperance`, interest preservation).

**Verification Gate for Phase 1:**
- `cargo test --release` passes with zero obs overflows (`nonfinite_obs.jsonl` empty).
- 1,500-game eval shows clear improvement on scaling/deck-fixing decks (`Ghost`, `Zodiac`, `Abandoned`, `Nebula`, `Erratic`).

---

### Phase 2 — Neuro-Symbolic Tactical Layer in Rust
**Target Gold Stake Greedy Win Rate:** `~45–50% → ~60–65%`  
**Core Idea:** Offload combinatorial play scoring & exact joker ordering math from neural attention weights to deterministic Rust search.

#### 2A. Exact In-Round Play & Reorder Scoring (`antezero_sim_rs`)
Reuse `sim`'s existing `top_plays`, `previews`, and virtual scoring engine to evaluate candidates at **zero neural cost**:
1. **Optimal Play Preview Table (`N_HAND_VERBS` / Top-K candidates):**
   - During `State::SelectingHand`, compute in Rust:
     - Best deterministic score (`log10(1 + score)` and `score / remaining_chips`) achievable for each legal `PLAY_*` verb (with current joker order AND best joker permutation!),
     - **Guaranteed Lethal Flag** (`score_min >= remaining_chips` even assuming worst-case RNG like 1/4 `Bloodstone` or Lucky procs),
     - Expected econ/scaling triggers (`Lucky` potential, `Gold` cards held, `Blue/Purple Seal` held vs played, `Dna`/`Sixth Sense`/`Vagabond` conditions, `Green Joker`/`Ride the Bus`/`Supernova`/`Obelisk` mult delta).
2. **Exact Shop/Joker Order Oracle (`auto-order` or scored hint):**
   - For the 2–5% of states where `order_may_matter(&Game) == true` and `nj <= 5` (`5! = 120` permutations, ~`15 µs` in Rust), evaluate or rank exact joker orderings against the current hand / upcoming Blind rather than spending sequential RL decisions learning permutation math.
   - **Guardrail (Utility Copying):** Keep this as a **scored feature/hint** rather than a hard auto-order override (or only hard-override on guaranteed lethal with no active end-of-round econ triggers). Optimal scoring order is often *wrong* when `Blueprint`/`Brainstorm` should copy `Burglar` (blind start), `DNA`/`Sixth Sense` (hand 1), `Mail-In Rebate` (discards), `Mime` (end-of-round Gold/Blue Seals), or `Perkeo` (shop exit).

#### 2B. Policy Architecture Integration (`training/models/policy.py`)
- Append per-verb/per-op preview embeddings (`[lethal, chips_ratio, scaling_delta, econ_delta]`) directly into the action-logit scorer (`verb_head` / `glob_head`), giving the Transformer exact tactical arithmetic while preserving full expressive control for edge cases (e.g., intentionally *not* playing lethal on hand 1 to farm `Wee Joker`, `Square Joker`, `DNA`, or `Gold Seals`).

**Verification Gate for Phase 2:**
- Zero lethal misses on Ante 1–8 rounds in audited traces (`0%` avoidable hand-play throws when winning hand exists in current hand).
- Greedy Gold Stake crosses **`>= 55–60%`** on 1,500 fixed games.

---

### Phase 3 — Transition to Pure Win-Probability Objective (`P(win)`)
**Target:** Uncap true Ante-8 optimality (`+5–10%` on tricky econ/pivot decisions, setting up Phase 4 search).

#### Exact Recipe (`config.py` / `train_rl.py`)
1. **Trigger condition:** Only activate once fixed-seed greedy Gold Stake win rate reaches **`>= 45%`** (around `p = 0.5`, binary win variance `p(1-p)` is maximal so `0/1` returns carry rich signal).
2. **Reward & Horizon Change:**
   - Expose `--reward-blind` in `RLConfig` / `train.py` (currently fixed `1.0` in Rust defaults) and anneal **`reward_blind: 1.0 → 0.5 → 0.0`**.
   - Disable `win_log` in reward (keep `reward_win = 1.0`, `reward_lose = 0.0`, `reward_lose_partial = 0.0`) so `V(s)` literally estimates **`P(win)` ∈ `[0, 1]`**, not blind count + `log10(chips)` endless farming.
   - Switch **`endless_ante = 8`** (clean horizon ending at the Ante-8 Boss win; keeps ~15% faster throughput and avoids diluting `V(s)` with Ante 9–16 score variance).
   - Keep `gamma = 1.0` and raise `gae_lambda` carefully (`0.95 → 0.98`, or use **TD(λ) against Phase 1 `p_win_run` auxiliary head** + multi-step Monte Carlo win outcomes) since every episode reward is cleanly bounded in `[0, 1]`.
   - **Guardrail (Transition Stability):** Keep a light **KL penalty anchored to the frozen Phase 2 checkpoint** during the first `50M–100M` steps of the `reward_blind → 0.0` transition so removing shaped rewards doesn't cause temporary policy drift before the `0/1` critic settles.

**Verification Gate for Phase 3:**
- Policy willingness to skip weak Ante 1 blinds (`Investment Tag` / `Voucher Tag`), hold `$25+` interest, and pivot off falling-off common flat-mult jokers into `xMult` builds increases measurably while Ante 1–3 survival stays high.

---

### Phase 4 — Batched Shop + Round Search-Guided Policy Iteration (Gumbel AlphaZero / Expert Iteration)
**Target Gold Stake Greedy Win Rate:** `~60–65% → ~85–90%+`  
**Core Breakthrough:** Overcome PPO's finite GAE horizon by training the network on multi-Ante search targets across **shops, packs, blind skips, and rounds**.

#### 4A. Upgrade `search.py` to Cross-Game Batched Determinized MCTS / Gumbel-Zero
Right now [search.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/search.py) searches **1 game serially** and only searches Ante-8 shops (`endgame=True`) by rolling out all the way to `GAME_MAX=800`. To scale to all shops and Antes 1–8 fast:
1. **Cross-game generator scheduler** (matching AnteZero's `RoundSearch.run` batching architecture):
   - Multiplex **128–512 games simultaneously** into one `BalatroVecEnv` + unified GPU forward queue so shop & round searches saturate the RTX 5090 in large `1,024–8,192` microbatches.
2. **Value-bootstrapped short-horizon Shop Search (critical speedup):**
   - Instead of rolling shop candidates (`BUY`, `REROLL`, `OPEN_PACK`, `SELL`, `SKIP_BLIND`) all the way to Ante 8, evaluate each candidate over `W = 8–16` determinized worlds for **3–6 blinds (~1–2 Antes)** or up to the next Boss, then bootstrap leaf states with **`p_win(s_T)` from the Phase 1/3 critic**!
   - Cuts shop search cost by **~15–20×** while making every shop buy/reroll decision directly optimize `P(win | build_after_next_ante)`.
3. **Gumbel Top-K Sequential Halving (`Gumbel MCTS`):**
   - Sample `m = 16` actions without replacement with Gumbel noise, allocate simulation budget via Sequential Halving over `k` candidates, and compute the exact improved policy target `π_improved` over completed Q-values.
   - **Guardrail (Determinization Hygiene / Strategy Fusion):** Use **root-level determinization** (evaluate candidate root actions across `W = 8–16` independent worlds where unseen deck/shop RNG is re-seeded per world, averaging root Q-values) or open-loop MCTS — never let a single search tree peek ahead at a fixed determinized shop/draw order and commit to a world-specific line.
   - **Guardrail (Round Branching Factor):** During rounds, treat Phase 2's top-$K$ distinct candidate plays/discards (highest score, best econ/seal farm, best scaling trigger, best discard-for-outs) as **macro-actions** in the MCTS tree instead of branching over raw multi-step card-pick permutations. Save full Gumbel MCTS branching for shops, packs, vouchers, and blind skips.

#### 4B. Expert Iteration / Self-Play Distillation Loop (`training/reinforcement/ex_it.py`)
1. **Generate search rollouts:** Run 50k–100k search-guided games across all 15 Gold Stake decks (storing `(obs, mask, sel_spec, picks, π_improved, z_win)` in a prioritized replay dataset).
2. **Policy + Critic Distillation:** Train the Transformer to minimize:
   $$\mathcal{L} = \text{KL}(\pi_{\text{search}} \,\|\, \pi_\theta) + \mathcal{L}_{\text{pick\_CE}}(\text{search picks}) + \mathcal{L}_{\text{HL-Gauss}}(V_\theta, z_{\text{win}})$$
3. **Interleave short on-policy PPO + `P(win)` fine-tuning** between Expert Iteration cycles so the base proposal policy improves hand-in-hand with search.

**Verification Gate for Phase 4:**
- 1,500-game fixed Gold Stake benchmark reaches **`>= 80–85%` instinct** and **`>= 88–92%` with test-time search**.

---

### Phase 5 — Hard-Seed Mining & Hindsight Failure Curriculum
**Target Gold Stake Win Rate:** `~90% → ~95–99%+` (approaching theoretical ceiling per deck)

Once win rate passes `~85–90%`, uniform random seeds spend 90% of compute on easy wins with near-zero advantage signal.

#### 5A. Automated Failure Harvester & Heavy Solver
1. **Failure Ring Buffer (`tools/mine_hard_seeds.py`):**
   - Run high-throughput greedy + light-search eval across 50,000+ seeds per deck; record every `(deck, stake=8, seed, state_at_loss_ante_minus_1)` where the current model lost.
2. **Offline Deep Search Re-Solver:**
   - Rewind each failed seed to Ante 1 (and also to 1 Ante before death), then throw **100×–300× determinized Gumbel/MCTS compute** (`gate=64, final=128`, multi-Ante rollouts) with diverse exploratory priors (`top_p` shop lines, blind skips, high-variance Tarot/Spectral plays) specifically to find **at least one winning trajectory** on that "impossible" seed.
   - **Guardrail (No RNG-Peeking / Fair Partial-Information Search):** Even when mining a specific failed seed, the offline solver's determinized worlds **must re-randomize all unseen future RNG** (future shop queues, booster pack contents, unseen draw pile order, Lucky/Wheel procs) from the current decision point forward. Never distill trajectories found by searching on the fixed seed's true future RNG, or you will teach the policy "psychic" high-variance habits (e.g., burning `$15` rerolling only because `Blueprint` happened to be on reroll #3).
3. **Hindsight Training Mix (`StartPool` + Replay):**
   - Mix discovered winning trajectories from hard seeds (especially `b_black`, `b_plasma`, `b_painted`, and lethal bosses `The Plant`, `The Needle`, `Violet Vessel`, `Cerulean Bell`) at `20–30%` weight alongside fresh Gold Stake Expert Iteration data.

#### 5B. Production Inference Tuning ([eval.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/eval.py) & [live_play.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/live_play.py))
- Enable combined **Round + Value-Bootstrapped Shop Search** (`--search --search-shop`) at adaptive compute: fast instinct on >98%-win-confidence states, deep search (`64–128` worlds) when `P(win)` drops below `90%` or in Ante 7–8.
- *(Ceiling note: Certain extreme Gold Stake seeds—most notably unfavorable Ante 1 shops on Black Deck with `-1 hand` and `-$1` scaling—may have zero mathematically winning sequences even with full RNG foresight, putting the true theoretical upper bound near ~95–98% across all 15 decks and ~99%+ on standard/economy decks.)*

---

## 4. Operational Checklists & Key Commands

### Step-by-Step Phase Gate Checklist
- [x] **v0 (`rl_run1`, `474M` steps):** `12.33%` fixed greedy Gold (`1,500` games), `REORDER_JOKERS` identified (`29.4%`) + LR bottleneck diagnosed.
- [x] **v1 (`rl_run2`, active / in training):** Reaching `~600M–1.0B` steps → optional `1e-5` polish + `soup.py` before switching simulator wheel.
- [x] **Phase 1 (Obs + HL-Gauss Critic + `p_win`):** Implemented `deck_stats` + `macro_ctx` + zero-padded loader + `HLGaussValueHead` + `AuxiliaryHeads` + `--all-stakes` eval heatmap (`testing/test_phase1.py` 5/5 pass).
- [x] **Phase 2 (Neuro-Symbolic Rust Previews):** Implemented `sim/src/balatro/tactical_preview.rs` (`play_preview` `12×8` + `tactical_ctx` `1×32`, `OBS_SIZE = 8640`) + `training/models/tactical.py` (`TacticalEncoder`) + zero-disruption `8282/8512 → 8640` checkpoint migration.
  - **Next activation step (once active background training stops):** run `cd training/reinforcement/antezero_sim_rs/sim/py && maturin develop --release` to install the `8640`-dim wheel, then warm-start Phase 2 PPO (`--weights training/weights/<run>/best.pt --critic-type hl_gauss --aux-heads ...`) toward **`~60–65%` greedy**.
- [x] **Phase 3 (`P(win)` Objective):** Implemented `--pwin-mode`, `reward_blind` annealing in `RolloutCollector`, `endless_ante=8`, `gae_lambda=0.98`, and frozen `AnchorPolicy` KL transition guardrail (`training/reinforcement/anchor.py`, `testing/test_phase3.py` 4/4 pass). Activate once Phase 2 crosses **`>= 45%`** fixed-seed Gold greedy (`python -m training.train_rl --name rl_phase3_pwin --weights training/weights/rl_<phase2_run>/best.pt --pwin-mode --share-ctl --start-frac 0.05 --start-frac-end 0.0`) → target **`~65–72%` greedy**.
- [x] **Phase 4 (Batched Shop+Round Expert Iteration):** Implemented `BalatroVecEnv.load_slots` (`balatro.rs`), Gumbel AlphaZero operators & macro-actions ([mcts.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/mcts.py)), cross-game multiplexed `BatchedSearchEngine` with value-bootstrapped short-horizon Shop Search ([search.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/search.py)), `bfloat16` prioritized `SearchReplayDataset` ([replay.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/replay.py)), Expert Iteration + interleaved `P(win)` PPO loop ([ex_it.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/ex_it.py) / `python -m training.train_exit`), and `--search-shop` support in `eval.py` & `live_play.py`. → target **`~85–90%+`**.
- [x] **Pre-Phase-4 Diagnostic Audit & Search Upgrades ([phase2_4_search_audit.md](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/notes/phase2_4_search_audit.md)):** Diagnosed 450 Gold Stake episodes on `rl_rl_run4_p2/best.pt` (`47.78%`) and 300 on `rl_phase3_pwin_v2/best.pt` (`46.33%`), uncovering `0.0%` blind skipping, `0.0%` Hand-1 `DNA` / Disc-1 `Trading Card`, suppressed `Blueprint`/`Brainstorm` utility positioning (`0.0%–31.6%`), `14.6%–14.9%` lethal clear misses (69% card-pick misses), and collapsed PPO priors overpowering `sigma(Q)`. Fixed via `HandMasker`-validated symbolic combat/utility macro-candidates + copy-joker permutations (`mcts.py`), `prior_mix=0.03` + `q_span_floor=0.12` Gumbel scaling, Boss `BlindSelect` utility-reorder search & `risk_gate` guard (`search.py`), `kl_prior` replay priority + `max_steps_per_game=3000` (`ex_it.py`, `config.py`), and `held_card_value` + Hand-1 solo-`6` shortlist (`tactical_preview.rs`, pending WSL `maturin develop --release` after active Phase 3 stops).
- [ ] **Phase 5 (Hard-Seed Mining):** Offline deep-solve lost seeds + replay → **`~95–99%+`**.

### Useful Commands

```powershell
# 1. Monitor rl_run2 progress
Get-Content training/metrics/rl_rl_run2/summary.md

# 2. Final 1e-5 LR polish once rl_run2 reaches ~600M-1B steps (~50M-100M steps)
python -m training.train_rl --name rl_run2_polish --weights training/weights/rl_rl_run2/best.pt --stake-only 8 --lr 1e-5 --lr-floor 1e-5 --start-frac 0.05 --start-frac-end 0.0 --share-ctl --kl-start 0 --total-steps 100000000

# 3. Checkpoint soup (average last 5 periodic checkpoints) & benchmark
python -m training.reinforcement.soup --run-dir training/weights/rl_rl_run2 --last-k 5 --out training/weights/rl_rl_run2/soup.pt --eval-episodes 300 --reorder-mask

# 4. High-precision 1,500-game fixed Gold Stake evaluation (100/deck)
python -m training.reinforcement.eval --weights training/weights/rl_rl_run2/best.pt --episodes 1500 --seed 500000 --greedy-only --reorder-mask

# 5. Benchmark Batched Gumbel Round + Value-Bootstrapped Shop Search
python -m training.reinforcement.eval --weights training/weights/<run>/best.pt --episodes 150 --seed 200000 --greedy-only --reorder-mask --search --search-shop

# 6. Pre-Phase-4 failure-mode diagnostics & targeted search upgrade verification
python -m tools.diagnose_failures --weights training/weights/rl_rl_run4_p2/best.pt --episodes 450 --out-json tools/diag_run4_p2.json
python -m tools.verify_search_upgrades --weights training/weights/rl_phase3_pwin_v2/best.pt --episodes 0

# 7. Rebuild Rust wheel once active training stops, then launch Phase 4 Expert Iteration
# cd training/reinforcement/antezero_sim_rs && maturin develop --release && cd ../../..
python -m training.train_exit --name phase4_exit_v1 --weights training/weights/rl_phase3_pwin_v2/best.pt --cycles 12 --games-per-cycle 1024 --concurrent-games 128 --shop-horizon-blinds 2

# 8. Watch Mode live inside Balatro (auto-picks latest best exit_/rl_ checkpoint, with Shop+Round Search)
python -m training.live_play --search --search-shop --reorder-mask --watch-weights
```
