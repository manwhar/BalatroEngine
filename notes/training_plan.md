# Balatro Engine — Superhuman RL & Search Training Plan

**Goal:** Push Gold Stake win rate from our current **`52%–56%`** greedy plateau toward **`~65%–80%+`** via **Stage D selective intra-shop beam search + distillation into `Policy` + `ShopPreviewEncoder`**, and then toward **`~80%–90%+` across all 15 decks** with test-time search and non-peeking Phase 5 hard-seed mining.

> [!IMPORTANT]
> **Strategic Pivot Summary (Post-Stage-C Empirical Audit):**
> 1. **What Stage C (`phase3_pwin_shop_v1`, 482M steps) proved:** Pure model-free `0/1` PPO on `d384×8` plateaus in the **mid-50s greedy** (`52%–55%`, `best.pt` `56.00%` on 600 games), even with `gae_lambda=0.995` and entropy annealing (`0.71 -> 0.51`). In addition, sharing the `8.7e-6` trunk LR kept `ShopPreviewEncoder` near-zero (`std = 0.001–0.0026`), and back-and-forth `[A,B] -> [B,A]` joker swaps bloated `act_jmove_share` to `23%`.
> 2. **Path to `65%–80%+` → `80%–90%+`:** Fix `--shop-preview-lr-mult` (`15–20×` head LR) and universal `--toggle-cost` (`~0.002`), and prioritize **Stage D selective depth 2–3 intra-shop beam/tree search** (`Sell -> Buy -> Reroll -> Pack -> Reorder`) scored by calibrated `V(s)` + Rust `BuildPreview` (`<2–4s/game`), **distilling those multi-step shop decisions back into `Policy` + `ShopPreviewEncoder`** alongside **non-peeking per-deck hard-seed Phase 5 mining**.

---

## 1. Verified Empirical Ground Truth

### Historical Progression (Fixed-Seed `eval_seed=200000`, 300 Gold Games unless noted)

| Run | Architecture / Objective | Steps | Best Greedy WR | Notes |
|---|---|---:|---:|---|
| `rl_rl_run1` | `d384×8` baseline PPO (`OBS=8282`) | `570M` | `18.00%` | `12.33%` on 1,500-game fixed Gold audit (`b_black 14%`, `b_plasma 16%`) |
| `rl_rl_run2` | Rust speedups + `reorder_mask` + `share_ctl` | `353M` | `27.33%` | Stopped before Phase 1 migration |
| `rl_rl_run3_p1` | Phase 1: `deck_stats` + `macro_ctx` + `hl_gauss` + `aux` (`OBS=8512`) | `585M` | `38.00%` | `best.pt` at `530.8M` steps |
| `rl_rl_run4_p2` | Phase 2: `tactical_preview.rs` + `TacticalEncoder` (`OBS=8640`) | `1.0B` | `48.67%` | `47.78%` on 450-ep audit (beat AnteZero `~46.1%` avg), `14.6%` lethal pointer leak |
| `rl_phase3_pwin_v2` | Phase 3: pure `P(win)` (`reward_blind=0`, `AnchorPolicy`) | `82.2M` | `50.67%` | Stopped early (`11.7%` of 700M budget) |
| `phase4_exit_v2` | Gumbel 1-ply ExIt (`H=2`, 3 cycles, 1,536 games) | `3 cycles` | `50.33%` | Search WR `60.16%`, greedy drifted `50.0% -> 49.67% -> 47.33%` |
| `phase3_pwin_rustmask_v2` | Phase 2B `RustMaskGate` (`OBS=8928`) + pure `P(win)` PPO (`--kl-start 0 --lr 1.5e-5 --anchor-kl-coef 0.05`) | `262.1M` | **`52.60%`** *(1,500g)* | `[50.07%..55.12%]`, `b_black 26%`, `b_plasma 47%`; `diag_rustmask_v2` `52.33%` (`SKIP_BLIND=0%`, `62` reorders/game) |
| `phase3_pwin_shop_v1` | Stage A+B (`OBS=9144`, `gae=0.995`, `ent_target 0.70->0.40`, `unblock_skip=0.10`) | `482.0M` *(u7,355)* | **`53.60%`** *(1,500g)* | `[51.07%..56.11%]`, `b_yellow 79%`, `b_zodiac 70%`, `b_black 16%`; `diag_shop_v1` `55.33%` (`92.5` reorders/g, `21.5` rerolls/g, `SKIP=0%`) |

### 15,000-Game Greedy Baseline ([gold_15k_eval.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/weights/exit_phase4_exit_v2/gold_15k_eval.json), Pre-Step-2, 1,000/Deck)
- **Overall:** **`48.15%`** (`[47.35%..48.95%]`, mean Ante `6.61`).
- **Strongest decks:** `b_yellow 69.7%`, `b_blue 64.5%`, `b_ghost 59.4%`, `b_magic 56.1%`, `b_zodiac 54.7%`, `b_green 54.5%`, `b_red 51.3%`, `b_checkered 50.0%`.
- **Primary drags:** **`b_black 16.9%`** (205/1,000 losses in Ante 1 alone; 469/1,000 in Antes 1–3), **`b_nebula 34.2%`**, **`b_anaglyph 36.1%`**, **`b_plasma 39.0%`** (277/1,000 losses in Antes 5–6).
- **Universal bottleneck:** Across almost all decks, **Antes 5–6** form the largest loss spike (macro scaling, economy management, and joker-build pivots — not hand execution).

### Step 2 (`RustMaskGate`, `OBS_SIZE: 8640 -> 8928`) Zero-Shot Audit (`tools/diagnose_failures.py`, 300 Games, `seed_start=100000`)
Evaluating `exit_phase4_exit_v2/best.pt` zero-shot with `RustMaskGate`:
- **Greedy WR:** `48.00% -> 49.33%`; round losses after lethal seen: `12 -> 7`.
- **Lethal-available play failed clear:** `17.3% (1,089 / 6,306) -> 13.1% (778 / 5,959)`.
- **Chosen-hand lethal pointer misses:** **`318 -> 7`** (97.8% reduction!).
- **Remaining bottlenecks exposed:**
  1. The residual `13.1%` lethal failures are **verb-selection errors** (picking generic `ACT_PLAY` or a non-lethal `PLAY_*` verb instead of a lethal `best_ht`, plus `9,486` lethal-not-played steps), not card-pointer misses.
  2. **`SKIP_BLIND` is completely dead: `0.0%`** (`0 / 3,788` opportunities; `0 / 196` on `tag_investment`), buried during `1B` earlier steps with `reward_blind=1.0` which explicitly rewarded clearing blinds over skipping.
  3. Policy averages **`18.6` rerolls/game**, burning late-shop cash instead of holding interest or pivoting cleanly.

### Why 1-Ply Flat ExIt (`phase4_exit_v2` / Planned `phase4_exit_v3`) Cannot Reach Superhuman
1. **`H=4, m=16` Search Eval (`training/weights/exit_phase4_exit_v2/search_h4_150_eval.json`, 150 Games, Zero-Shot `RustMaskGate`):**
   - **Greedy:** `48.00%` (mean Ante `6.60`) vs **Search:** **`56.67%`** (`[48.67%..64.33%]`, mean Ante `6.97`, **`+8.67%`**).
   - **Per-deck search (`n=10/deck`):** `b_anaglyph 90%`, `b_blue 80%`, `b_yellow 80%`, `b_nebula 70%`, `b_checkered 70%`, `b_black 30%`, `b_erratic 20%`.
   - **Prohibitive cost:** **`15,680.85s` (`4.35h` = `104s/game`)**, running `18,353` round searches (`11,902` gate passes) + **`25,419` shop searches (`169` shop searches/game)** and `7,730` overrides (~3,500 games per 100 GPU-hours vs PPO's ~50k+ games/hr).
2. **Algorithmic Flaw in [search.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/search.py) (`BatchedSearchEngine`):**
   - Current search is **1-ply flat Monte Carlo rollout**, NOT tree search: it branches only at depth 1 and runs steps `2..110` greedily. It cannot evaluate coupled 2–5 step shop combos (`Sell -> Buy -> Reroll -> Pack -> Reorder`), and 4-world binary rollout variance (`std ~ 0.25`) swamps `0.03–0.08` EV differences between shop choices.
   - `phase4_exit_v2` confirmed this: Cycle 1 `200` distill steps regressed to `41.33%` (rolled back); Cycle 2 `post_distill_win=50.33%` dropped after interleaved PPO (`ppo_win_fresh=27.1%`); Cycle 3 finished with `policy_kl=0.798`, `top1_agree=71.9%`, `val_loss=2.73`, `brier=0.130` (`47.33%` final greedy despite `60.16%` search WR).
3. **Decision:** **Explicitly deprecate / defer `phase4_exit_v3` (`H=5` 1-ply ExIt)** until greedy reaches `~65–72%+` and search is redesigned around multi-step intra-shop tree search over shop previews + calibrated `V(s)`.

### Stage C (`phase3_pwin_shop_v1`, `482M` Steps) Empirical Findings & Audit ([gold_1500_eval.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/weights/rl_phase3_pwin_shop_v1/gold_1500_eval.json) & [diag_shop_v1.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/diag_shop_v1.json))
Stopped at `u7,355 / 8,000` (`482.0M` steps). Fixed 1,500-game Gold Stake eval hit a new all-time high of **`53.60%`** (`[51.07%..56.11%]`, up `+1.0%` from `52.60%`; `600`-game diagnostic **`55.33%`**; `b_yellow 79%`, `b_zodiac 70%`, `b_painted 59%`, `b_anaglyph 50%`, `b_abandoned 52%`; Blue Seal lethal hold `93.7%`, Gold Card `88.9%`, Steel Card `87.7%`), but greedy plateaued in the mid-50s while **`b_black` (`16%`), `b_plasma` (`39%`), and `b_nebula` (`40%`)** remained the only decks `≤ 40%`. Auditing `metrics.csv`, `ckpt.pt`, and `diag_shop_v1.json` revealed five concrete failure modes:
1. **`ShopPreviewEncoder` stayed near-zero under the frozen trunk LR:** Sharing Adam's `8.7e-6` trunk LR from `ZeroLinear` on ~25% shop/pack/blind-select steps left `shop_preview.glob_proj.weight` at `std=0.00096` and `buy_bias.weight` at `std=0.00134` (`absmax=0.00255`, vs `tactical.` `std=0.0423`). **Fix:** Dedicated `15×–20×` head LR (`--shop-preview-lr-mult`).
2. **Greedy `REORDER_JOKERS` exploded to `92.45`/game (`22.9%` of all steps, `85.2%` unneeded):** Stochastic training sampled random swaps (`moved=true`, bypassing `--unneeded-reorder-penalty`), while greedy `argmax` collapsed to identity `[0,1]` (`47,261 / 55,471` unneeded). **Fix:** Universal `--toggle-cost` (`~0.002`) on every `REORDER_JOKERS` step.
3. **`generic_PLAY` (`ACT_PLAY`) lethal verb misses jumped `+72%` (`888 -> 1,525`):** While `RustMaskGate` lethal usage rose `17.0% -> 52.2%` (`sub5 = 0.2%`), `61%` of all `2,495` lethal failures (`18.9%`) came from picking generic `ACT_PLAY` instead of a declared lethal `PLAY_*` verb (`29,968` lethal-not-played steps, `25` round losses after lethal seen). **Fix:** Add tactical lethal-verb guard / combat check in Stage D and distill clean declared lethal verbs.
4. **`SKIP_BLIND` remained `0.00%` (`0 / 7,817`; `0 / 383` on `tag_investment`) & rerolls rose to `21.48`/game:** Binary `0/1` PPO variance over 300 steps could not separate `+2%–6%` Ante-1 skip EV or restrain late-shop reroll burn (`$25+` exits `46.2%`). **Fix:** Include `BlindSelect` (`SKIP_BLIND` vs `SELECT_BLIND`) and `Reroll` vs `EndShop` inside Stage D intra-shop beam search.
5. **Model-free `0/1` PPO ceiling on `d384×8`:** Pure model-free `0/1` PPO (`Var(R)=0.25`, 1 epoch, ~300-step horizon) plateaus in the **mid-50s greedy**. **Stage D selective intra-shop + `BlindSelect` beam search over `V(s)` + `BuildPreview`**, distilling multi-step shop/skip/combat decisions back into `Policy` + `ShopPreviewEncoder` (with heavy weighting on **`b_black`, `b_plasma`, `b_nebula`**), is the primary path to `65%–80%+`.

---

## 2. Roadmap to ~80–90%+ Superhuman Gold Stake

> [!IMPORTANT]
> **Mandatory Evaluation Gate Rule:** All promotion gates and checkpoint comparisons MUST use **1,500-game fixed-seed Gold Stake evals** (`100 games/deck`, `seed=100000`, 95% CI `±2.5%`). Retire 300-game evals (`±5.6%` noise) for go/no-go decisions.

---

### Gate 0 — Post-`phase3_pwin_rustmask_v2` Baseline Audit
*(Run immediately after live WSL PID `6324` completes update `4000/4000`)*
1. Benchmark `training/weights/rl_phase3_pwin_rustmask_v2/best.pt` on 1,500 fixed Gold Stake seeds (`seed=100000`) and run `tools/diagnose_failures.py` (`--episodes 600`) to record post-RL lethal-play, `RustMaskGate`, reroll, and per-deck loss distributions.
2. Rebuild the WSL `antezero_sim` wheel (`OBS_SIZE = 9144`) in `~/balatro-venv` before launching Stage C.

---

### Stage A — Shop & Virtual-Round Capacity Previews (`OBS_SIZE: 8928 -> 9144`)
**Goal:** Give the shop/pack/blind-select policy explicit arithmetic on whether the current build beats the upcoming blind & boss and how much every shop joker, voucher, pack card, joker sell, or consumable changes that capacity.

#### A1. Rust Simulator (`sim/src/balatro/shop_preview.rs`, `obs.rs`, `mod.rs`)
- Reuses [preview.rs](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/obs/preview.rs) & [preview_items.rs](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/obs/preview_items.rs) via a per-env `preview_cache: Vec<BuildPreview>` (`PREVIEW_CACHE = 4`) in `BalEnv`.
- **Strict zero-peeking:** Active only in `Phase::Shop | Phase::Pack | Phase::BlindSelect`; emits exact `0.0` in combat/terminal states and whenever `hide_face_down` sees any face-down joker (and skips per-slot item previews for face-down items). Uses canonical deck+hand+discard multiset + reseeded virtual rounds; preserves `MoveJoker` / `Reroll` / `OpenBooster` cache hits.
- **Appended `OBS_GROUPS` (`23 -> 29` groups, preserving `0..8928` bit-for-bit):**
  - `shop_cap_ctx` (`1 × 16`, `8928..8944`): `has_preview`, `cap_boss.{log_ratio, ratio_feat, p_clear}`, `cap_next.{log_ratio, ratio_feat, p_clear}`, `is_boss_next`, `ln1p(chips)`, `hands/5`, `boss_deficit`, `next_deficit`, `joker_slots_free`, and `structural_order_suboptimal`.
  - `shop_preview` (`8 × 4`, `8944..8976`): `[gain, ratio, p_clear, mark]` per shop card.
  - `voucher_preview` (`4 × 4`, `8976..8992`): per shop voucher.
  - `pack_preview` (`8 × 4`, `8992..9024`): per open pack item.
  - `joker_preview` (`20 × 4`, `9024..9104`): sell delta per owned joker.
  - `cons_preview` (`10 × 4`, `9104..9144`): use delta per held consumable (e.g. `Black Hole` / Observatory Planet).

#### A2. PyTorch Architecture & Zero-Disruption Migration ([tactical.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/models/tactical.py), [policy.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/models/policy.py), [io.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/models/io.py))
- Add `ShopPreviewEncoder` (`ZeroLinear` throughout so migrated `8928` checkpoints preserve step-0 logits & values bit-for-bit while receiving immediate non-zero gradients):
  1. `glob_proj` (`216 -> 2*d`) into `Policy.h0`.
  2. Per-zone `4 -> d` token biases (`joker_card_proj`, `cons_card_proj`, `shop_card_proj`, `voucher_card_proj`, `pack_card_proj`, gated by `mark > 0.5`) aligned with `CARD_GROUPS`.
  3. Direct action-logit biases onto `BUY_*`, `BUY_USE_*`, `REDEEM_*`, `PICK_*`, `SELL_JOKER_*`, `USE_CONS_*`, `SELL_CONS_*`, `REORDER_JOKERS`, and `[SELECT_BLIND, SKIP_BLIND, END_SHOP, REROLL]`.

---

### Stage B — Pure-`P(win)` RL Credit Assignment & Exploration Fixes
1. **Entropy-Target Annealing (`config.py`, `schedules.py`, `ppo.py`, `train.py`):**
   - Expose `--ent-target`, `--ent-target-end`, `--ent-target-anneal-updates`, `--ent-start`, `--ent-coef-min` (`default=1e-4`), `--ent-coef-max`.
   - Fix `PPOTrainer.update` when `share_ctl=True` so `ent_ctl` still runs and updates `ctl["ent"]`.
2. **Eliminate `REORDER_JOKERS` Entropy Farming (`balatro/mod.rs`, `policy.py`, `collector.py`):**
   - Fix `reorder_unneeded` in Rust to trigger when `!moved || !order_may_matter(&self.g)` (catching no-op identity permutations like `[0]` or `[0, 1]`).
   - Exclude `REORDER_JOKERS` and `JOKER_*` actions + `REORDER_JOKERS` pointer picks from PPO's entropy bonus without altering policy log-probabilities, plus optional `--unneeded-reorder-penalty` (`0.001`).
3. **Long-Horizon GAE (`--gae-lambda 0.995`, `--start-frac 0.0`):**
   - Pure Gold Stake episodes from Ante 1 (`gamma=1.0`, `reward_blind=0.0`, `0/1` `P(win)` returns, `HLGaussValueHead` on `[0, 1]`) with `lam=0.995` (`0.995^{100} = 0.61` vs `0.95^{100} = 0.006`) so Ante 1–3 econ decisions assign credit cleanly to Ante 8 wins.
4. **Clean `SKIP_BLIND` Unblocking (`io.py`, `train.py`):**
   - `--unblock-skip-prob 0.10` resets `glob_head.weight[SKIP_BLIND] = glob_head.weight[SELECT_BLIND]` and sets `bias` for `10%` stochastic conditional `P(SKIP_BLIND)` on **both** `net.model` and `AnchorPolicy.model` (full `ratio = 1.0` PPO gradient, `0%` step-0 greedy disruption, zero `AnchorPolicy` tug-of-war).
5. **Upgraded Failure Diagnostics (`tools/diagnose_failures.py`):**
   - Track `RustMaskGate` activation rate (all / lethal / `<5`-card non-lethal) and split lethal failures into true chosen-hand execution misses vs `ACT_PLAY` / wrong-hand verb misses.

---

### Stage C — Long-Horizon Pure Gold `P(win)` PPO (`~50–53% -> ~65–72%+` Greedy)
- Train `phase3_pwin_shop_v1` for **`500M–1.5B` pure Gold steps** (`start_frac=0.0`, `stake_only=8`, `gae_lambda=0.995`, `ent_target: 0.70 -> 0.40`, `unblock_skip_prob=0.10`, `lr=1.5e-5`, `kl_start=0`, `anchor_kl_coef=0.05` annealed over `1500` updates) initialized from `rl_phase3_pwin_rustmask_v2/best.pt`.
- **Gate C (1,500-game eval at `500M` and `1.0B` steps):**
  - Target **`>= 63–68%+` greedy** (`b_black >= 30%+`, `SKIP_BLIND > 0%` on weak/Investment tags, `< 12` rerolls/game, `act_jmove_share < 4%`).
  - **Conditional capacity scaling (`d512 × 12`):** Only distill replay into `d512 × 12` if Stage C `d384 × 8` genuinely saturates cleanly across 500M+ steps with preview features already utilized and `brier`/`loss` limited by model capacity.

---

### Stage D — Two-Stage Intra-Shop Beam Search, `d512 × 12` Distillation, & Hard-Deck Phase 5
**Realistic Targets:** `d384 × 8` + Stage D beam (`~60%–66%` greedy / **`~68%–75%`** test-time search) → `d512 × 12` beam-ExIt distillation + Phase 5 hard-seed mining (`~70%–78%` greedy / **`~80%–88%+`** test-time search, with `b_black` ~60%–75%).

1. **Two-Stage Selective Intra-Shop + `BlindSelect` Beam Search (Avoiding `V(s)` Goodharting):**
   - **Stage 1 (Fast Proposal Beam):** Operate **inside** `Shop` / `Pack` / `BlindSelect` with `Sell -> Buy -> Reroll -> Pack -> Redeem -> Reorder` sequences (beam width `B = 6..8`, depth `2–3` macro actions), including `SKIP_BLIND` vs `SELECT_BLIND` and `EndShop` (`$25` interest) vs `Reroll` (re-randomizing unseen RNG across `W` worlds for any stochastic shop/pack/tag action). Prune `REORDER_JOKERS` unless `shop_cap_ctx[15] > 0.5` or copy/at-blind jokers require it. Rank candidates via `V(s_exit)` + Rust `BuildPreview` (`cap_next`, `cap_boss`) to select the **top 2–4 finalist builds**.
   - **Stage 2 (Selective Finalist Verification):** Do **not** trust raw on-policy `V(s)` alone on OOD shop pivots or `SKIP_BLIND`. Whenever finalists are close, disagree with the base policy, or `cap_boss.p_clear < 0.85`, verify the **top 2–4 finalists** with short `1–2` blind determinized rollouts before committing — grounding search in true gameplay while staying **20×–40× faster** (`< 2–5s/game`) than flat 1-ply rollouts (`104s/game`).
   - **Tactical Lethal-Verb Guard & Combat Cleanup:** Whenever `tactical_ctx[0] > 0.5` and `Policy` picks generic `ACT_PLAY` or a non-lethal `PLAY_*` verb, inject Rust's guaranteed-lethal `best_ht` `(verb, rust_mask)` as a top candidate (and enforce on `hands_left == 1` with no `DNA`/`Sixth Sense` conflict) to eliminate the `1,525` `ACT_PLAY` misses and `25` lethal-throw losses.
2. **Pull Capacity Scaling (`d512 × 12`, ~45M params) Into Stage D ExIt:**
   - The `shop_v1` per-deck trade-off (`b_yellow +7%, b_anaglyph +12%` while `b_black -10%, b_blue -10%, b_plasma -8%`) shows `d384 × 8` (`16.8M` params) is saturating across 15 decks × 150 jokers. Once Stage D beam search proves a `+5%–10%` search lift, distill clean beam-search replay traces (`pi_beam`, `z_win`, awakened `ShopPreviewEncoder` via `--shop-preview-lr-mult`, and `--toggle-cost 0.002`) directly into **`d512 × 12`** rather than waiting for `d384 × 8` to hit `68%` greedy.
3. **Non-Peeking Hard-Seed Phase 5 Mining (`tools/mine_hard_seeds.py`):**
   - Emphasize **`b_black`**, **`b_plasma`**, and **`b_nebula`** (`2×–3×` weight) plus Ante 1–3 and Ante 5–6 failure seeds using **re-randomized unseen future RNG** from each decision point (zero psychic reroll peeking).
   - Distill solved lines + beam-search targets iteratively into `d512 × 12` (`-> ~80%–88%+` across all 15 decks).

---

## 3. Operational Checklists & Key Commands

### Milestone Checklist
- [x] **Phases 1–2 (`8512` -> `8640`):** `hl_gauss`, `aux`, `deck_stats`, `macro_ctx`, `tactical_preview.rs`, `TacticalEncoder` -> `48.67%` greedy (`48.15%` 15k audit).
- [x] **Step 2 (`OBS_SIZE = 8928`):** `play_masks` + `RustMaskGate` zero-shot cut chosen-hand lethal pointer misses **`318 -> 7`** (`49.33%` 300-ep zero-shot).
- [x] **`phase3_pwin_rustmask_v2` (`262.1M` steps):** **`52.60%`** on 1,500 fixed Gold Stake games (`b_black 26%`, `b_plasma 47%`).
- [x] **Stage A (`OBS_SIZE: 8928 -> 9144`):** Implemented `shop_preview.rs` + `ShopPreviewEncoder` + zero-disruption `8928 -> 9144` migration tests + throughput verified (`97.5k sps`).
- [x] **Stage B:** Implemented `ent_target` annealing (`share_ctl=True` fix), `REORDER_JOKERS` entropy exclusion + `reorder_unneeded` fix, `gae_lambda=0.995` + `start_frac=0.0`, `unblock_skip_blind`, and `diagnose_failures.py` upgrades.
- [x] **Stage C (`phase3_pwin_shop_v1`, `482M` steps):** Stopped at `u7,355` (**`53.60%`** on 1,500 fixed games, `55.33%` 600g diag); proved pure `0/1` PPO plateaus in mid-50s on `d384×8` with deck-vs-deck capacity trade-offs and identified `--shop-preview-lr-mult`, universal `--toggle-cost`, `generic_PLAY` lethal misses, and `SKIP_BLIND=0%`.
- [ ] **Next — RL Fixes + Two-Stage Stage D Beam Search:** Add `--shop-preview-lr-mult` + `--toggle-cost`, build two-stage `Shop`+`BlindSelect` beam search (fast `V(s)`+`BuildPreview` proposal → selective 1–2 blind finalist rollout verification) + lethal-verb guard (`-> ~68%–75%` search on `d384×8`).
- [ ] **Stage D2 — `d512 × 12` Beam-ExIt Distillation + Hard-Deck Phase 5 (`b_black`, `b_plasma`, `b_nebula`):** Distill clean beam-search traces into `d512 × 12` (~45M params) and mine non-peeking hard seeds (`-> ~70%–78%` greedy / `~80%–88%+` test-time search).

### Canonical Commands (PowerShell & WSL)

```powershell
# 1. Monitor live Phase 3 run without interrupting it
Get-Content training/metrics/rl_phase3_pwin_rustmask_v2/summary.md

# 2. Mandatory 1,500-game fixed-seed Gold Stake promotion gate (100/deck, CI ±2.5%)
python -m training.reinforcement.eval --weights training/weights/rl_phase3_pwin_rustmask_v2/best.pt --episodes 1500 --seed 100000 --greedy-only --reorder-mask

# 3. Failure-mode & RustMaskGate diagnostic audit
python -m tools.diagnose_failures --weights training/weights/rl_phase3_pwin_rustmask_v2/best.pt --episodes 600 --out-json tools/diag_rustmask_v2.json
```

```bash
# 4. ONLY AFTER PID 6324 finishes: rebuild WSL wheel (OBS_SIZE=9144) and launch Stage C pure Gold PPO
source ~/balatro-venv/bin/activate
cd /mnt/c/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine
maturin develop --release -m training/reinforcement/antezero_sim_rs/sim/py/Cargo.toml

python -u -m training.reinforcement.train \
  --name phase3_pwin_shop_v1 \
  --weights training/weights/rl_phase3_pwin_rustmask_v2/best.pt \
  --anchor-weights training/weights/rl_phase3_pwin_rustmask_v2/best.pt \
  --pwin-mode --stake-only 8 --start-frac 0.0 --start-frac-end 0.0 \
  --total-steps 524288000 --reward-blind 0.0 --reward-blind-anneal-updates 0 \
  --critic-warmup-updates 0 --gae-lambda 0.995 \
  --lr 1.5e-5 --lr-floor 8e-6 --kl-start 0 \
  --anchor-kl-coef 0.05 --anchor-kl-anneal-updates 1500 \
  --ent-coef 0.004 --ent-coef-min 0.0001 --ent-start 0 \
  --ent-target 0.70 --ent-target-end 0.40 --ent-target-anneal-updates 6000 \
  --unneeded-reorder-penalty 0.001 --unblock-skip-prob 0.10 \
  --eval-every 200 --eval-episodes 600 \
  --share-ctl --compile
```
