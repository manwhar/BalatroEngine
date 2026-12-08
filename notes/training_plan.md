# Balatro Engine — Superhuman RL & Search Training Plan

**Goal:** Push Gold Stake win rate beyond our verified **`59.27%`** greedy all-time high (`rl_d512_pwin_v2/last.pt`, `d512×12`, `43.0M` params) toward **genuinely superhuman play** (`~74%–82%+` greedy / `~80%–86%+` test-time search medium-term, closing the gap toward human `~95%` Black Deck / `98%+` overall).

> [!IMPORTANT]
> **Strategic Pivot Summary (Post-`d512_pwin_v2` & `exit_d512_beam_exit_v1` Forensic Audit):**
> 1. **New All-Time High, Clear Diminishing Returns:** Scaling `d384×8 -> d512×12` via online DAgger + pure `P(win)` PPO reached **`59.27%`** (`[56.76%..61.73%]`, `mean_ante=7.03`, `blinds=20.12`) on 1,500 fixed Gold Stake games (`b_blue 81%`, `b_magic 74%`, `b_zodiac 71%`, `b_yellow 70%`, `b_black 20%`, `b_nebula 48%`, `b_anaglyph 47%`, `b_plasma 49%`). However, `v1` (`u1–5000`, `164M` steps) bought **`+6.06%`**, while the next `465M` steps (`v1` tail + `v2`) bought only **`+1.34%`** (`b_black` remained stuck at `20%` even under `4×` sampling).
> 2. **Stage D3 (`exit_d512_beam_exit_v1`, 2-ply `V(s)` `--shop-beam` ExIt) is DEPRECATED / STOPPED:** On clean `d512×12`, 2-ply `--shop-beam` failed to beat greedy consistently (`d512_v1`: `-3.33%`, `d512_v2/best`: `-3.33%`, `d512_v2/last`: `+3.33%` within `±11%` 150-game noise while rerolls worsened `22.69 -> 25.73/g`). Two full ExIt cycles (`1,024` games, `312k` transitions) produced **`50.98%` / `54.30%` search** vs `52.29%` weighted greedy (`~0% to +2%` lift, `5.1%` override rate) and `eval_greedy_win` drifted `61.67% -> 60.67% / 61.33%`. Previous `70%–88%+` forecasts for 2-ply ExIt are retired.
> 3. **Three Verified Root Causes Stalling Us Around `~59%–64%`:**
>    - **PPO `--skip-explore-prob` KL Bomb ([collector.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/collector.py), [ppo.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/ppo.py)):** Forced `SKIP_BLIND` actions stored the model's tiny tail log-prob (`-10..-20`) instead of behavior log-prob; unclipped `ratio > 1.2` on `A < 0` spiked `kl = 5.1M` (`v1`) and **`kl = 4.40e9`, `pg = 3,764`, `gnorm = 1.80e8` (`v2`)**, starving `63.4%` (`6,091 / 9,600`) of `v2` updates to `kl_factor < 0.5`.
>    - **64-Step GAE Bootstrapping Illusion & Search Winner's Curse ([search.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/search.py)):** Reported `EV ≈ 0.82–0.84` measures 64-step GAE self-consistency, while true full-game MC **`brier = 0.104 → RMSE = 0.32`** (`R² = 0.58`; `~0.35–0.45` in Antes 1–4) — **6–30× noisier** than shop `ΔP(win)` (`0.01–0.05`). Meanwhile `END_SHOP` is evaluated once at depth 1 while `BUY`/`SELL`/`REROLL` take `max` over noisy depth-2 children, creating systematic bias toward shop churn (`25.73` rerolls/g).
>    - **Structural Leaks Between `59%` and Human `95%–98%`:** (a) Shop economy churn (`22.69` rerolls/g, `20.62` sells/g, only `44.8%` `$25+` exits; `ShopPreviewEncoder` blind to price, interest thresholds, rental/perishable drain, scaling, boosters, and econ vouchers), (b) `~60–70%` seed-luck variance in `0/1` PPO, (c) zero combat/discard hypergeometric solver & `19/600` (`3.2%`) lethal throws (`RustMaskGate` fires on `59.6%` of lethal plays), and (d) `toggle_cost = 0.002` + 5-step permutation pointer (`85.0%` identity collapse!) + entropy exclusion killing `Blueprint`/`Brainstorm` utility swapping (`Mail 12.8%`, `Mime 0%`, `Cartomancer 7.1%`, `Burglar 20%`).

---

## 1. Verified Empirical Ground Truth

### Historical Progression (Fixed-Seed Gold Stake `seed=100000` 1,500g unless noted)

| Run | Architecture / Objective | Steps (Best @) | 1,500g Gold WR *(or 300g `eval_seed=200000`)* | Notes |
|---|---|---:|---:|---|
| `rl_rl_run1` | `d384×8` baseline PPO (`OBS=8282`) | `570M` | `18.00%` *(300g)* | `12.33%` on 1,500g Gold audit (`b_black 14%`, `b_plasma 16%`) |
| `rl_rl_run2` | Rust speedups + `reorder_mask` + `share_ctl` | `353M` | `27.33%` *(300g)* | Stopped before Phase 1 migration |
| `rl_rl_run3_p1` | Phase 1: `deck_stats` + `macro_ctx` + `hl_gauss` + `aux` (`OBS=8512`) | `585M` (`530.8M`) | `38.00%` *(300g)* | — |
| `rl_rl_run4_p2` | Phase 2: `tactical_preview.rs` + `TacticalEncoder` (`OBS=8640`) | `1.0B` | `48.67%` *(300g)* | `47.78%` on 450-ep audit, `14.6%` lethal pointer leak |
| `rl_phase3_pwin_v2` | Phase 3: pure `P(win)` (`reward_blind=0`, `AnchorPolicy`) | `82.2M` | `50.67%` *(300g)* | Stopped early |
| `phase4_exit_v2` | Gumbel 1-ply ExIt (`H=2`, 3 cycles, 1,536 games) | `3 cycles` | **`48.15%`** *(15k baseline)* | Search `60.16%`, greedy drifted `50.0% -> 47.33%`; `b_black 16.9%`, `b_nebula 34.2%`, `b_plasma 39.0%` |
| `rl_phase3_pwin_rustmask_v2` | Phase 2B `RustMaskGate` (`OBS=8928`) + pure `P(win)` PPO | `262.1M` (`262.1M`) | **`52.60%`** *(1,500g)* | `[50.07%..55.12%]`, `ante=6.78`, `b_black 26%`, `b_plasma 47%` |
| `rl_phase3_pwin_shop_v1` | Stage A+B (`OBS=9144`, `gae=0.995`, `ent 0.70->0.40`, `unblock_skip=0.10`) | `484.9M` (`170.4M`) | **`53.60%`** *(1,500g)* | `[51.07%..56.11%]`, `ante=6.69`, `b_yellow 79%`, `b_black 16%`; `92.5` reorders/g, `1,525` `ACT_PLAY` misses |
| `rl_phase3_pwin_shop_v2` | Stage D0 cleanup (`--shop-preview-lr-mult 20 --toggle-cost 0.002 --lethal-generic-play-penalty 0.02 --skip-explore-prob 0.15`) | `157.3M` (`last.pt`) | **`53.07%`** *(1,500g)* | `[50.54%..55.58%]`, `ante=6.74`, reorders `92.5 -> 9.15/g`, `ACT_PLAY` misses `1,525 -> 42`, `buy_bias.std` `12.6×` awake |
| `exit_d512_beam_v1` | Offline 500k beam replay (`d512×12` from scratch) | `5 cycles` | `15.83%` *(600g)* | `top1=84.9%`, `pick_acc=93.9%`, `brier=0.019` on replay = offline memorization |
| `distill_d512_dagger_v1` | Online DAgger (`d384×8 shop_v2/last -> d512×12`) | `54.5M` (`45.9M`) | **`51.87%`** *(1,500g)* | `ante=6.67`, `blinds=19.17`; clean bootstrap with calibrated `HLGauss` + `aux` |
| `rl_d512_pwin_v1` | Pure `P(win)` PPO (`d512×12`, `43.0M` params) | `314.6M` (`163.8M`) | **`57.93%`** *(1,500g)* | `[55.42%..60.41%]`, `ante=6.96`, `b_black 16%`, `b_nebula 47%`; tail KL-starved (`min_lr=3.76e-9`) |
| `rl_d512_pwin_v2` (`best`) | Pure `P(win)` PPO (`kl_min_factor=0.25`, `4× b_black`) | `314.6M` (`150.7M`) | **`59.00%`** *(1,500g)* | `[56.49%..61.46%]`, `ante=7.00`, `b_black 24%`, `tag_investment` skips `9.1%` |
| **`rl_d512_pwin_v2` (`last`)** | End of `v2` (`u=9600`, `4.18B` cum. steps) | `314.6M` (`314.6M`) | **`59.27%`** *(1,500g)* | **`[56.76%..61.73%]`, `ante=7.03`, `blinds=20.12`** (`63.4%` of updates still KL-choked by `--skip-explore-prob` bug!) |
| `exit_d512_beam_exit_v1` | Stage-1 `--shop-beam` ExIt (`d512×12`, 2 cycles) | `1,024` games | `61.33%` *(600g)* | Weighted search `50.98%` / `54.30%` vs `52.29%` greedy; `5.1%` overrides; **STOPPED / DEPRECATED** |

### Diagnostic Audit of `rl_d512_pwin_v2` ([diag_d512_pwin_v2.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/diag_d512_pwin_v2.json), 600 Games, `58.67%` WR)

**Loss timing across 1,500 fixed games (`611` losses in `gold_1500_last_eval.json`):**
- **Antes 1–3:** `244` losses (**`39.9%`** — `A1: 81`, `A2: 94`, `A3: 69`; **`b_black` loses `47/80` here**).
- **Antes 4–6:** `277` losses (**`45.3%`** — `A4: 80`, `A5: 114`, `A6: 83`; **`b_plasma` collapses in A5–6**, dying with `$18.65` avg).
- **Antes 7–8:** `90` losses (**`14.7%`** — `A7: 41`, `A8: 49`).

#### Verified Root Causes of Specific Bottlenecks

1. **`DNA (0/5)`, `Sixth Sense (0/7)`, `Trading Card (0/26)` (Real Bugs, Small Overall Ceiling):**
   - **No legality bug:** Simulator triggers cleanly (`scoring.rs:36-40, 178`, `lifecycle.rs:293`) and `(lo, hi) = (1, nh.min(5))` allows 1-card plays/discards (`mod.rs:977`).
   - **`Sixth Sense` bug (`tactical_preview.rs:258-282, 386-405`):** Injects solo un-debuffed `6` into `tier2`, but `best_s0[11]` compares non-lethal High Cards strictly by raw chip score `s0 > prev_s0` (`line 398`), so any `7..A` / Enhanced / Stone card immediately overwrites and deletes `six_mask`.
   - **Zero tactical/discard preview & buy/sell starvation:** `DNA` has no shortlist target and `Trading Card` has zero discard preview (>99.8% of discards are 4–5 cards, giving zero pointer gradient to stop at 1 card). Both `tactical.py:94` (`RustMaskGate` `+1.5` prior) and `preview_items.rs:274-358` (`gain=0.0` for econ/utility jokers) bias against buying/keeping them; `ids.rs:399` emits `joker_live=(0, 0)`.
   - **Realistic WR ceiling:** Across 600 games they appear in `<0.5%–0.8%` of games (`5`–`26` decision steps). Fixing them cleanly is worth **`~+0.1% to +0.8%` overall WR** — worth fixing, but *not* a primary WR driver.

2. **`Blueprint` / `Brainstorm` Utility Copying (`Mail-In Rebate 15/117 = 12.8%`, `Mime 0/11`, `Cartomancer 1/14`, `Burglar 3/15`):**
   - **Reward penalty makes swaps negative-EV (`collector.py:321-323`):** Every utility copy requires **2 reorders** (swap onto utility -> swap back onto scoring) with **`toggle_cost = 0.002`**, costing **`-0.004` (`-0.4%` raw `P(win)`) per round**. Over 15 rounds that is `-6%` `P(win)` penalty, strictly outweighing the `+0.1%–0.3%` per-round EV of copying `Mail`/`Cartomancer`/`Mime`!
   - **85.0% identity permutation collapse (`mod.rs:948-953, 1399`):** `REORDER_JOKERS` requires an exact 5-step sequence-ordered permutation (`lo=hi=min(nj,5)`), and cannot directly touch slots `≥ 6`. In `diag_d512_pwin_v2.json`, **`1,746 / 2,055` (`85.0%`)** of `REORDER_JOKERS` calls picked the identity `[0, 1, 2, ...]`, leaving only **`0.515` real moves/game**.
   - **Entropy & oracle suppression:** Both action (`policy.py:501-505`) and pointer (`policy.py:939-940`) entropy are zeroed for `REORDER_JOKERS`. Meanwhile `tactical_preview.rs:500-553` is disabled when lethal or when `nj > 5` (`MAX_ORACLE_JOKERS=5`, breaking Black Deck & Negatives!) and suppresses side-effect moves (`line 537`), while `preview.rs:266-282` canonically assumes `Blueprint`/`Brainstorm` already copy `Burglar` regardless of actual slot order!

3. **Biggest True WR Leaks & Observation Blind Spots (`obs.rs`, `ids.rs`, `preview_items.rs`, `tactical_preview.rs`):**
   - **Leak #1 — Shop Economy Churn (`20.62` sells/g, `22.69` rerolls/g, `$25+` interest = `44.8%` vs `53.4%` in `shop_v2`):** Drives `85.3%` of losses (`b_black 20%`, `b_nebula 48%`, `b_plasma 49%`). `ShopPreviewEncoder` (`shop_preview` / `joker_preview` / `pack_preview` / `voucher_preview`) is **100% blind to price, `$25` interest breaks, Rental `-$3/round` drain, Perishable timers, econ/scaling jokers (`gain=0.0`), Tarots/Spectrals/Standard cards in packs, closed `boosters`, and economy vouchers**. Also missing `ante + 1` chip targets, `PlayingCard.played_this_ante` (`The Pillar`), `Temperance` live `ab.money`, and `b_plasma` `(chips+mult)^2/4` ranking in `candidates.rs:139`.
   - **Leak #2 — Lethal Execution Throws (`19/600 = 3.2%` of all games = `~+2.5%–3.2%` WR):** `1,120 / 12,240` (`9.15%`) lethal-available plays failed (`chosen_ht_lethal = 312`, `other_nonlethal_ht = 786`, `generic_PLAY = 22`) because `RustMaskGate` only activates on `59.6%` of lethal plays (`40.4%` fall back to noisy `pick_cards`) and `TACTICAL_SAMPLES = 4`.
   - **Leak #3 — Dead Blind Skipping (`56 / 8,142 = 0.69%`) -> Hurts `b_anaglyph (47%)`:** `collector.py:232` caps `--skip-explore-prob` strictly to Antes 1–3 (`cur_ante <= 3`), starving Antes 4–7 Double Tag cash-ins (`tag_negative 0/277`, `tag_orbital 0/294`).
   - **Leak #4 — Missing Combat/Discard Lookahead & Mid-Tier Scaling Leaks:** `Purple Seal 56.8%`, `Square Joker 17.6%`, `Ride the Bus` resets `15.6%`, `Vagabond <= $4` `49.0%`, `Card Sharp 52.8%`.

---

## 2. Revised Realistic Roadmap Beyond `59.3%`

> [!IMPORTANT]
> **Mandatory Evaluation Gate Rule:** Promotion gates require **1,500-game fixed-seed Gold Stake evals** (`100/deck`, `seed=100000`, `±2.5%` CI). Lift estimates below are **standalone marginal lifts over `59.3%`** and are **sub-additive**. Reaching `90%–95%+` human Gold Stake play will **not** come from more `0/1` PPO or 2-ply on-policy beam iterations — it requires Phases **E1–E3**.

| Phase | Core Interventions | Realistic Target (1,500g Greedy) | Search WR | Key Gate Criteria |
|---|---|---:|---:|---|
| **E0 — Clean Bugfixes** *(Immediate)* | Fix `skip_explore_prob` KL bomb (`d` clamp + behavior logp + Antes 4–7 Double Tags); charge `toggle_cost` ONLY on `reorder_unneeded` no-ops; deterministic/phase-aware `Blueprint`/`Brainstorm` utility swaps; `MAX_ORACLE_JOKERS` -> `8`; fix `Sixth Sense` overwrite & `b_plasma` `rough_score`; strict last-hand / lethal-throw guard; econ/scaling `shop_preview` features (`price`, interest breaks, rental/perishable, `ante+1` chips, `Temperance`, `played_this_ante`). | **`62%–65%`** | `64%–68%` | Zero KL bombs (`kl < 0.01`), `Blueprint` utility copy `> 75%`, lethal throws `< 3/600` |
| **E1 — Paired-Seed CRN RL + Full-MC Value** | **Common-Random-Numbers (GRPO / RLOO across `K=4–8` shared-seed envs):** center advantages per `(deck, seed)` to cancel `60–70%` seed-luck variance; train `HLGaussValueHead` on **true full-episode MC `z_win`** instead of 64-step truncated GAE; scenario curriculum (`b_black` Ante 1–3, Ante 4–6 pivots, rare entities `DNA`/`Trading`/`Vagabond`/`Baron`/`Obelisk`/`Blueprint`). | **`66%–73%`** | `69%–76%` | `b_black >= 38%–50%`, full-game `brier < 0.085` (`RMSE < 0.29`), `$25+` exits `>= 60%` |
| **E2 — Rust Combat & Discard Solver + DAgger** | Fast `<1–3ms` Rust stochastic DP / hypergeometric rollout solver exploiting **known remaining deck composition** to jointly maximize `P(clear blind)` and secondary value (hands saved, seals, Gold/Steel, `Green`/`Bus`/`Square`/`Wee`/`DNA`/`Trading`), distilled into `d512×12` via online DAgger (`online_distill.py`). | **`70%–78%`** | `74%–80%` | `b_black >= 48%–58%`, lethal clear `> 99%`, Purple/Blue/Gold retention `> 90%` |
| **E3 — Pessimistic Multi-Ante Shop Search** | Replace 2-ply `V(s)` beam with **depth-balanced Expectimax** (`END_SHOP` vs `BUY`/`REROLL`), an **`N`-member pessimistic value ensemble (`LCB = mean - β·std`)** calibrated on full MC returns, and paired-seed CRN multi-blind/ante rollout verification; distill into `Policy` + hard-seed mining. | **`74%–82%`** | **`80%–86%+`** | Search strictly beats greedy by `>= +3%–5%` on 600g (`rerolls/g <= 14`) |

---

## 3. Milestone Checklist

- [x] **Phases 1–2 (`8512 -> 8640`):** `hl_gauss`, `aux`, `deck_stats`, `macro_ctx`, `tactical_preview.rs` (`48.67%` 300g, `48.15%` 15k).
- [x] **Step 2 (`OBS=8928`) & `phase3_pwin_rustmask_v2`:** `RustMaskGate` -> **`52.60%`** (1,500g).
- [x] **Stages A–C (`OBS=9144`, `phase3_pwin_shop_v1`):** Shop previews + `gae=0.995` -> **`53.60%`** (1,500g).
- [x] **Stage D0 (`phase3_pwin_shop_v2`):** Reorders `92.5 -> 9.15/g`, `ACT_PLAY` misses `1,525 -> 42`, `buy_bias.std` `12.6×` -> `53.07%` (1,500g).
- [x] **Stage D1 / D1b:** Rejected offline 500k memorization (`15.83%`); built `online_distill.py` streaming DAgger -> **`51.87%`** `d512×12` (1,500g).
- [x] **Stage D2 (`rl_d512_pwin_v1` & `v2`):** Reached **`59.27%`** on 1,500g (`mean_ante=7.03`); forensic audit identified `--skip-explore-prob` KL bomb (`kl=4.40e9`), `toggle_cost` killing `Blueprint`, `MAX_ORACLE_JOKERS=5` on `b_black`, and shop economy churn (`22.7` rerolls/g).
- [x] **Stage D3 (`exit_d512_beam_exit_v1`, 2-ply `V(s)` ExIt) — FALSIFIED & STOPPED:** Confirmed `~0%–2%` search lift over clean `d512` due to `RMSE=0.32` leaf `V(s)` noise & asymmetric-depth Winner's Curse.
- [ ] **Next — Phase E0:** Kill `skip_explore_prob` KL bomb, restrict `toggle_cost` to `reorder_unneeded` + add phase-aware `Blueprint`/`Brainstorm` utility swaps, expand `MAX_ORACLE_JOKERS` -> `8`, fix `Sixth Sense` / `Plasma` / lethal execution, and enrich econ/scaling `obs` (`-> 62%–65%`).
- [ ] **Phase E1:** Paired-Seed CRN PPO (`K=4–8` envs/seed) + full-episode MC `z_win` critic calibration + `b_black`/rare-joker scenario curriculum (`-> 66%–73%`).
- [ ] **Phase E2:** Fast Rust hypergeometric Combat & Discard Solver + online DAgger distillation (`-> 70%–78%`).
- [ ] **Phase E3:** Pessimistic Value Ensemble + depth-balanced CRN multi-ante Shop Search (`-> 74%–82%` greedy / `80%–86%+` search).
