# Balatro Engine — Superhuman RL & Search Training Plan

**Goal:** Push Gold Stake win rate from our current **`52%–56%`** greedy plateau toward **`~65%–80%+`** via **Stage D selective intra-shop beam search + distillation into `Policy` + `ShopPreviewEncoder`**, and then toward **`~80%–90%+` across all 15 decks** with test-time search and non-peeking Phase 5 hard-seed mining.

> [!IMPORTANT]
> **Strategic Pivot Summary (Post-Stage-C & Stage-D Benchmark Audit):**
> 1. **What Stage C (`phase3_pwin_shop_v1`, 482M steps) proved:** Pure model-free `0/1` PPO on `d384×8` reached **`53.60%`** on 1,500 fixed Gold Stake games (`55.33%` 600g diag), but plateaued in the mid-50s because `ShopPreviewEncoder` stayed near-zero under the `8.7e-6` trunk LR (`std = 0.001–0.0026`), `REORDER_JOKERS` bloated to `92.5`/game (`23%` of steps), `ACT_PLAY` lethal verb misses jumped `+72%` (`1,525`), and `SKIP_BLIND` remained `0.00%`.
> 2. **What Stage D (`--shop-beam`, 150 fixed games) proved:** Prior-regularized **Stage-1 depth-2 intra-shop beam search (`verify=0`)** jumped **`54.00% -> 61.33%` (`+7.33%`, `b_black 30% -> 50%`)** at **`4.50s/game`** (23× faster than flat 1-ply `104s/game`), while `lethal_verb_guard` eliminated `ACT_PLAY` lethal misses (`847` fixes, `gen_play_miss -> 0–2`). Naive Stage-2 1–2 blind rollouts regressed (`46%–49%`) due to `SKIP_BLIND` 2-blind survival bias + uncalibrated OOD `V(s)`, so Stage-2 verification defaults to `0` until `V(s)` is calibrated off-policy on skips.
> 3. **Ordered Path to `65%–80%+` Greedy → `80%–90%+` Search:** (1) Stage D0 (`phase3_pwin_shop_v2`, DONE — `last.pt` cut reorders `10.1×` to `9.15/g`, cut `ACT_PLAY` lethal misses `97.2%` to `42`, woke `ShopPreviewEncoder` `12.6×`, calibrated skip `V(s)`) → (2) **Stage D1b: Online DAgger Teacher-Student Distillation (`online_distill.py`, `d384×8 → d512×12`)** streaming 100% fresh Gold Stake rollouts (`~131M` steps, ~35–45 min) to bootstrap `d512×12` cleanly to **`52%–55%+` greedy** without offline memorization → (3) **Stage D2: `d512×12` Pure `P(win)` PPO** (`315M–500M` steps) → (4) **Stage D3: `d512×12` Stage-1 `--shop-beam` ExIt + Non-Peeking Phase 5 Hard-Seed Mining**.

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

### Stage D — RL Cleanup (`shop_v2`), Online DAgger (`d384 → d512`), `d512 × 12` PPO, & Beam-ExIt + Phase 5
**Realistic Targets:**
- **Stage D0 (`phase3_pwin_shop_v2`, DONE):** `last.pt` (`u=2400`) hit `53.07%` 1,500g greedy (`ante=6.74`, `blinds=19.35`), cut reorders `92.5 → 9.15/g` (`10.1×`), cut `ACT_PLAY` lethal misses `1,525 → 42` (`97.2%`), woke `ShopPreviewEncoder` `12.6×` (`buy_bias.std=0.0169`), boosted `$25+` interest `46.2% → 53.4%`, and proved `d384×8` is capacity-saturated.
- **Stage D1 Offline Audit (`exit_d512_beam_v1`, FAILED — Offline Memorization):** 4 cycles + 2,000 `--distill-replay` steps on the `500k`-transition `replay.pt` (~1,700 unique games) reached `pick_acc=93.9%`, `top1_agree=84.9%`, `brier=0.019` on replay, but held-out Gold Stake greedy eval plateaued at **`15.83%`** (`ante=4.60`). Root cause: `500k` offline transitions is far too narrow to train a `43M`-param `d512×12` transformer with random embeddings from scratch.
- **Stage D1b (`online_distill.py` DAgger, ~35–45 min):** Stream `131M` fresh Gold Stake transitions (`d384×8 last.pt → d512×12`, `teacher_rollout_prob 1.0 → 0.25`) with dense soft KL on actions, `RustMaskGate`, card picks, `HLGauss` value logits, and `aux` heads → **`52%–55%+` greedy** with fully calibrated `P(win)` critic.
- **Stage D2 (`d512 × 12` pure `P(win)` PPO, ~2.5–3.5 hr):** Break the `d384×8` ceiling → **`62%–68%+` greedy** (`b_black >= 35%–45%`, `b_plasma / b_nebula >= 50%–60%`).
- **Stage D3 (`d512 × 12` Stage-1 `--shop-beam` ExIt + Phase 5 Hard-Seed Mining, ~4–8 hr):** **`70%–78%+` greedy** / **`80%–88%+`** test-time search (`b_black` ~60%–75%).

#### Verified Stage D 150-Game Benchmark (`rl_phase3_pwin_shop_v1/best.pt`, `seed=100000`)
- **Greedy:** `54.00%` (`mean_ante=6.77`, `blinds=19.38`, `b_black=30%`, `0.22s/game`).
- **Stage-1 Prior-Regularized Beam (`verify=0`, [shop_beam_150_eval.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/weights/rl_phase3_pwin_shop_v1/shop_beam_150_eval.json)):** **`61.33%`** (`+7.33%`, `mean_ante=7.25`, `blinds=20.88`, `b_black=50%`, `b_abandoned=80%`, `b_yellow=70%`, **`4.50s/game`** — 23× faster than flat 1-ply `104s/game`).
- **Stage-2 Short-Horizon Rollouts (`v2`: `46.00%` / `9.32s/g`; `v3` confirmation gate: `49.33%` / `7.37s/g`):** Proved `lethal_verb_guard` eliminates `ACT_PLAY` misses (`847` fixes, `gen_play_miss=0–2`) and `REORDER_JOKERS` pruning cuts reorders (`92.5 -> 67.1/g`), but 2-blind `SKIP_BLIND` survival bias + uncalibrated OOD `V(s)` triggered `148` harmful skips (`blinds 20.88 -> 18.03`). **Decision:** Default `--shop-beam-verify-finalists 0` (Stage-1 beam + lethal-verb guard + reorder pruning) and calibrate `V(s)` on skips via PPO `--skip-explore-prob 0.15` first.

1. **Stage D0 — Targeted `150M`-Step RL Cleanup (`phase3_pwin_shop_v2`) Before ExIt:**
   - `--shop-preview-lr-mult 20.0` awakens `ShopPreviewEncoder` (`glob_proj`, `buy_bias`, zone card biases) without disturbing trunk KL.
   - `--toggle-cost 0.002` eliminates back-and-forth `[A,B] -> [B,A]` joker swaps (`92.5/g -> <5/g`) before search rollouts.
   - `--lethal-generic-play-penalty 0.02` penalizes picking generic `ACT_PLAY` when Rust proves a legal declared lethal `PLAY_*` (exempting Hand-1 `DNA`/`Sixth Sense`), permanently fixing `ACT_PLAY` lethal misses in pure greedy play.
   - `--skip-explore-prob 0.15` (Ante 1–3 strong tags only, exact model `lp` -> `ratio=1.0`) calibrates `V(s)` and `aux.p_win` on true full-game `0/1` outcomes of strong-tag skips (`tag_investment`, `tag_coupon`, `tag_rare`, `tag_negative`, `tag_double`, etc.).
   - Hard-deck weighting (`default_combo_weights`: **`b_black 3.0×`, `b_plasma 2.5×`, `b_nebula 2.0×`**).
2. **Stage D1 — Stage-1 `--shop-beam` ExIt Distillation into `d512 × 12` (`43.0M` Params):**
   - Generate `2,000–3,000` games of clean Stage-1 beam replay (`verify=0`, `lethal_verb_guard=True`, `REORDER_JOKERS` pruning, `~4s/game`) and distill directly into **`--student-preset d512`** (`d_model=512, layers=12, heads=16`, `42,977,100` params) to break the `d384 × 8` deck-vs-deck capacity ceiling.
3. **Stage D2 — `d512 × 12` PPO Polish & Non-Peeking Hard-Seed Phase 5 Mining (`tools/mine_hard_seeds.py`):**
   - Run `250M–500M` pure `P(win)` PPO steps on the distilled `d512 × 12` student, then mine non-peeking hard seeds on `b_black` Ante 1–3 and `b_plasma`/`b_nebula` Ante 4–6 losses (`-> ~70%–78%+` greedy / `~80%–88%+` test-time search).

---

## 3. Operational Checklists & Key Commands

### Milestone Checklist
- [x] **Phases 1–2 (`8512` -> `8640`):** `hl_gauss`, `aux`, `deck_stats`, `macro_ctx`, `tactical_preview.rs`, `TacticalEncoder` -> `48.67%` greedy (`48.15%` 15k audit).
- [x] **Step 2 (`OBS_SIZE = 8928`):** `play_masks` + `RustMaskGate` zero-shot cut chosen-hand lethal pointer misses **`318 -> 7`** (`49.33%` 300-ep zero-shot).
- [x] **`phase3_pwin_rustmask_v2` (`262.1M` steps):** **`52.60%`** on 1,500 fixed Gold Stake games (`b_black 26%`, `b_plasma 47%`).
- [x] **Stage A (`OBS_SIZE: 8928 -> 9144`):** Implemented `shop_preview.rs` + `ShopPreviewEncoder` + zero-disruption `8928 -> 9144` migration tests + throughput verified (`97.5k sps`).
- [x] **Stage B:** Implemented `ent_target` annealing (`share_ctl=True` fix), `REORDER_JOKERS` entropy exclusion + `reorder_unneeded` fix, `gae_lambda=0.995` + `start_frac=0.0`, `unblock_skip_blind`, and `diagnose_failures.py` upgrades.
- [x] **Stage C (`phase3_pwin_shop_v1`, `482M` steps):** Stopped at `u7,355` (**`53.60%`** on 1,500 fixed games, `55.33%` 600g diag); proved pure `0/1` PPO plateaus in mid-50s on `d384×8` with deck-vs-deck capacity trade-offs and identified `--shop-preview-lr-mult`, universal `--toggle-cost`, `generic_PLAY` lethal misses, and `SKIP_BLIND=0%`.
- [x] **Stage D Infrastructure & Benchmark:** Implemented `--shop-preview-lr-mult`, `--toggle-cost`, `--lethal-generic-play-penalty`, `--skip-explore-prob`, `3× b_black / 2.5× b_plasma / 2× b_nebula` weighting, `d512 × 12` preset (`43.0M` params), `lethal_verb_guard`, and `--shop-beam` (`54.00% -> 61.33%` `+7.33%` on 150g at `4.50s/game`).
- [x] **Stage D0 (`phase3_pwin_shop_v2`, `157M` steps):** `last.pt` (`u2400`) cut reorders `92.5 -> 9.15/g`, cut `ACT_PLAY` lethal misses `1,525 -> 42`, woke `ShopPreviewEncoder` `12.6×`, and confirmed `d384×8` capacity saturation (`53.07%` 1,500g).
- [x] **Stage D1 Offline Audit (`exit_d512_beam_v1`):** Confirmed `500k` offline transitions memorize (`top1=84.9%`, `brier=0.019`, held-out `15.83%`); implemented `online_distill.py` streaming DAgger to replace offline from-scratch bootstrap.
- [ ] **Next — Stage D1b (`distill_d512_dagger_v1`, `131M` steps, ~35–45 min):** Online DAgger `d384×8 last.pt → d512×12` (`-> 52%–55%+` greedy, calibrated `HLGauss` + `aux`).
- [ ] **Stage D2 (`rl_d512_pwin_v1`, `315M` steps, ~2.5–3.5 hr):** Pure `P(win)` PPO on `d512×12` (`-> 62%–68%+` greedy).
- [ ] **Stage D3 (`d512×12` Stage-1 `--shop-beam` ExIt + Non-Peeking Phase 5 Mining):** Fine-tune already-strong `d512×12` on beam-search replay & hard seeds (`-> 70%–78%+` greedy / `80%–88%+` search).

### Canonical Execution Commands (WSL2 `~/balatro-venv`)

```bash
source ~/balatro-venv/bin/activate
cd /mnt/c/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine

# Stage D1b: Online DAgger Teacher-Student Distillation d384x8 -> d512x12 (~35-45 min on RTX 5090)
python -u -m training.reinforcement.online_distill \
  --name d512_dagger_v1 \
  --teacher-weights training/weights/rl_phase3_pwin_shop_v2/last.pt \
  --student-preset d512 \
  --num-envs 512 --num-steps 64 --env-threads 16 \
  --total-steps 131072000 \
  --teacher-rollout-prob-start 1.0 --teacher-rollout-prob-end 0.25 \
  --teacher-rollout-anneal-updates 2000 \
  --minibatch-size 4096 --microbatch-size 2048 \
  --lr 4e-4 --lr-floor 4e-5 --lr-warmup-updates 50 --shop-preview-lr-mult 2.0 \
  --eval-every 200 --eval-episodes 600 --save-every 100 \
  --compile

# Gate D1b: Mandatory 1,500-game fixed-seed Gold Stake eval (~3-4 min)
python -m training.reinforcement.eval \
  --weights training/weights/distill_d512_dagger_v1/best.pt \
  --episodes 1500 --seed 100000 --greedy-only --reorder-mask \
  --out-json training/weights/distill_d512_dagger_v1/gold_1500_eval.json

# Stage D2: Pure P(win) PPO on DAgger-bootstrapped d512 x 12 (315M steps, ~2.5-3.5 hr)
python -u -m training.reinforcement.train \
  --name d512_pwin_v1 \
  --preset d512 \
  --weights training/weights/distill_d512_dagger_v1/best.pt \
  --anchor-weights training/weights/distill_d512_dagger_v1/best.pt \
  --pwin-mode --stake-only 8 --start-frac 0.0 --start-frac-end 0.0 \
  --total-steps 314572800 --reward-blind 0.0 --reward-blind-anneal-updates 0 \
  --critic-warmup-updates 0 --gae-lambda 0.995 \
  --lr 1.2e-5 --lr-floor 5e-6 --shop-preview-lr-mult 5.0 --kl-start 0 \
  --anchor-kl-coef 0.03 --anchor-kl-anneal-updates 1500 \
  --ent-coef 0.003 --ent-coef-min 0.0001 --ent-start 0 \
  --ent-target 0.45 --ent-target-end 0.30 --ent-target-anneal-updates 3000 \
  --toggle-cost 0.002 --lethal-generic-play-penalty 0.02 --skip-explore-prob 0.10 \
  --eval-every 200 --eval-episodes 600 \
  --share-ctl --compile

# Gate D2: 1,500-game Greedy + 150-game Stage-1 Beam Benchmark (~15 min)
python -m training.reinforcement.eval \
  --weights training/weights/rl_d512_pwin_v1/best.pt \
  --episodes 1500 --seed 100000 --greedy-only --reorder-mask \
  --out-json training/weights/rl_d512_pwin_v1/gold_1500_eval.json
python -m training.reinforcement.eval \
  --weights training/weights/rl_d512_pwin_v1/best.pt \
  --episodes 150 --seed 100000 --greedy-only --reorder-mask \
  --shop-beam --shop-beam-depth 2 --shop-beam-width 6 --shop-beam-worlds 4 \
  --shop-beam-verify-finalists 0 --search-batch-games 150 \
  --out-json training/weights/rl_d512_pwin_v1/shop_beam_150_eval.json
```
