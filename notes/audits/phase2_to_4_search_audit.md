# Phase 2–4 Empirical Diagnostic Audit & Search Upgrades

Detailed writeup of the pre-Phase-4 diagnostic audit, root-cause code fixes across our Gumbel MCTS / Expert Iteration / Rust tactical stack, and before/after verification ahead of launching Phase 4 overnight.

See also the high-level roadmap in [training_plan.md](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/notes/training_plan.md).

---

## 1. Context & Environment Constraints

- **Evaluated Checkpoints:**
  - Phase 2 ([`rl_rl_run4_p2/best.pt`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/weights/rl_rl_run4_p2/best.pt)): `hl_gauss` critic + `AuxiliaryHeads` (`P(win)` predicted via `aux.net`).
  - Phase 3 live run ([`rl_phase3_pwin_v2/best.pt`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/weights/rl_phase3_pwin_v2/best.pt)): running live in WSL PID `506` (~`35.4M` steps into `pwin_mode` at audit time).
- **Build Isolation:** Because WSL PID `506` actively held `antezero_sim` in memory, live `maturin develop` was deliberately avoided; Rust changes in [`tactical_preview.rs`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/balatro/tactical_preview.rs) were validated via `cargo test --release` plus an isolated `maturin build --release` wheel extracted to a temporary directory.

---

## 2. Baseline Gold Stake Failure-Mode Diagnostics

Measured with [`tools/diagnose_failures.py`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/diagnose_failures.py) across balanced 15-deck Gold Stake episodes (outputs saved to [`tools/diag_run4_p2.json`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/diag_run4_p2.json) and [`tools/diag_phase3_v2.json`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/diag_phase3_v2.json)):

### 2.1 Overall Win Rates, Worst Decks, & Failure Antes

| Metric | [`rl_rl_run4_p2/best.pt`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/weights/rl_rl_run4_p2/best.pt) (`450` eps) | [`rl_phase3_pwin_v2/best.pt`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/weights/rl_phase3_pwin_v2/best.pt) (`300` eps) |
|---|---:|---:|
| **Gold Stake Win Rate** | `47.78%` (`215/450`) | `46.33%` (`139/300`) |
| **Bottom 5 Decks** | `b_black` `13.33%` (`4/30`), `b_anaglyph` `33.33%` (`10/30`), `b_nebula` `33.33%` (`10/30`), `b_plasma` `36.67%` (`11/30`), `b_abandoned` `40.00%` (`12/30`) | `b_black` `0.00%` (`0/20`), `b_plasma` `35.00%` (`7/20`), `b_nebula` `40.00%` (`8/20`), `b_magic` `40.00%` (`8/20`), `b_painted` `40.00%` (`8/20`) |
| **Top 3 Decks** | `b_checkered` `66.67%`, `b_green` `60.00%`, `b_blue`/`b_painted` `60.00%` | `b_ghost` `65.00%`, `b_zodiac` `65.00%`, `b_red`/`b_green`/`b_blue`/`b_checkered` `55.00%` |
| **Mean Loss `$` on Worst Decks** | `b_black` `5.8`, `b_plasma` `18.9`, `b_nebula` `16.4`, `b_checkered` `22.2` | `b_black` `6.3`, `b_plasma` `18.9`, `b_nebula` `22.8`, `b_abandoned` `23.3` |
| **Failure Ante Histogram** | `{1:20, 2:34, 3:22, 4:38, 5:46, 6:40, 7:20, 8:15}` | `{1:17, 2:15, 3:15, 4:19, 5:32, 6:34, 7:24, 8:5}` |

Key takeaway: losses cluster sharply in **Antes 4–6** (and early **Ante 2** on Black Deck), while several losing runs on `b_plasma`, `b_nebula`, `b_abandoned`, and `b_checkered` die holding `~$16–$23` unspent.

### 2.2 Mechanic Usage, Seal Discipline, Utility Positioning, & Errors

| Category & Mechanic | `rl_rl_run4_p2` (`450` eps) | `rl_phase3_v2` (`300` eps) |
|---|---:|---:|
| **`DNA` (Hand 1) 1-card play** | `0.0%` (`0/9`, `gt1_play=2`, `non_play=7`) | `0.0%` (`0/12`, `gt1_play=4`, `non_play=8`) |
| **`Sixth Sense` (Hand 1 w/ 6)** | `n/a` (`0/0`) | `n/a` (`0/0`) |
| **`Trading Card` (Disc 1) 1-card** | `0.0%` (`0/6`, `gt1_disc=3`, `non_disc=3`) | `n/a` (`0/0`) |
| **`Mail-In Rebate` (Disc match)** | `89.7%` (`875/976`) | `90.2%` (`587/651`) |
| **`Vagabond` (`<= $4` shop / play)** | `45.8%` (`22/48`) / `36.4%` (`40/110`) | `21.1%` (`8/38`) / `12.9%` (`15/116`) |
| **`Green Joker` discards / steps** | `13.7%` (`925/6759`) | `12.8%` (`600/4683`) |
| **`Square Joker` exact 4-card play** | `12.9%` (`15/116`) | `17.2%` (`43/250`) |
| **`Ride the Bus` face plays** *(lower is better)* | `32.4%` (`105/324`) | `23.5%` (`69/294`) |
| **`Wee Joker` avail 2s played** | `70.0%` (`7/10`) | `n/a` (`0/0`) |
| **`Blackboard` clean held black** | `63.5%` (`970/1527`) | `63.8%` (`527/826`) |
| **`Baron` Kings held share** | `36.2%` (`21/58`) | `50.0%` (`43/86`) |
| **`Card Sharp` repeat hand hits** | `54.7%` (`847/1549`) | `57.2%` (`614/1073`) |
| **`Obelisk` reset rate** *(lower is better)* | `n/a` (`0/0`) | `30.8%` (`4/13`) |
| **`Blue Seal` held (all / lethal)** | `89.4%` / `89.1%` (`4270/4795`) | `89.9%` / `89.3%` (`2835/3173`) |
| **`Gold` / `Steel` held on lethal** | `84.2%` (`5142/6108`) / `78.8%` (`3035/3853`) | `83.7%` (`3593/4295`) / `78.8%` (`1798/2282`) |
| **`Purple` discarded / `Red` played** | `44.5%` (`2710/6088`) / `28.7%` (`841/2929`) | `46.1%` (`1745/3783`) / `31.6%` (`472/1496`) |
| **`Blueprint`/`Brainstorm` -> `j_burglar`** | `0.0%` (`0/22`) | `27.3%` (`3/11`) |
| **`Blueprint`/`Brainstorm` -> `j_cartomancer`** | `4.7%` (`2/43`) | `0.0%` (`0/1`) |
| **`Blueprint`/`Brainstorm` -> `j_mail`** | `9.5%` (`8/84`) | `31.6%` (`6/19`) |
| **`Blueprint`/`Brainstorm` -> `j_mime`** | `22.0%` (`9/41`) | `22.2%` (`4/18`) |
| **Overall Blind Skip Rate** | `0.0%` (`0/5725`; e.g., `0/293` `tag_investment`, `0/215` `tag_negative`) | `0.0%` (`0/3883`; e.g., `0/184` `tag_investment`, `0/131` `tag_negative`) |
| **`$25+` interest on shop exits** | `42.6%` (`3413/8004`) | `40.8%` (`2218/5436`) |
| **Rerolls / Sells / Reorders per game** | `18.51` / `10.19` / `36.12` | `18.94` / `10.33` / `38.98` |
| **Lethal avail play failed clear** | `14.9%` (`1357/9091`) | `14.6%` (`900/6170`) |
| **Lethal avail non-play / losses after lethal** | `14238` / `22` games | `10531` / `20` games |
| **Illegal / DeadEnds / UnneededReorders** | `0` / `0` / `0` | `0` / `0` / `0` |

A targeted probe splitting the `rl_rl_run4_p2` lethal-available play failures (`ok=1628`) found `same_ht_fail=73`, `any_play_fail=98`, and `diff_ht_fail=76` — i.e., **171 of 247 failed lethal plays (`~69%`) were card-pick pointer misses**, rather than inaccuracies in `tactical_preview.rs`. Additionally, high sell volume (`10.19–10.33` sells/game) and scenario inspection showed base policies frequently selling low-immediate-score conditional jokers (`j_dna`) directly in combat.

---

## 3. Root Causes Uncovered in Code Audit & Upgrades Applied

### 3.1 Symbolic Macro-Candidates & Utility `REORDER_JOKERS` ([`mcts.py`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/mcts.py))
- **Root Causes:**
  1. During `SelectingHand`, `build_macro_candidates_batch` only decoded `greedy_a`, forced oracle `PLAY_*` verbs (using the neural pointer, which still missed specific cards), and 6 stochastic samples — so zero-prior exact-count lines (1-card `DNA`, solo-`6` `Sixth Sense`, 1-card `Trading Card`, 4-card `Square Joker`, `Wee Joker` `2`s, exact `tactical_ctx[8:32]` `best.mask`) were never even evaluated in MCTS.
  2. `_REORDER_ID` was suppressed whenever `tc_arr[i, 5] >= 0.5` (`utility_conflict`) or in `Shop`/`BlindSelect` where `tc_arr` is zeros, and was excluded from stochastic samples — blocking MCTS from ever discovering `Blueprint`/`Brainstorm` utility positioning.
  3. Shops with `> top_m` legal actions could crowd out active upgrades/skips via noisy Gumbel Top-K ordering.
- **Upgrades:**
  - Added [`_utility_reorder_perms`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/mcts.py#L413-L483) and [`has_utility_reorder_opp`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/mcts.py#L486-L488) (skipping any state with face-down jokers so determinization hygiene holds cleanly) proposing exact `k = min(nj, 5)` permutations putting `Blueprint`/`Brainstorm` onto `Burglar`/`Cartomancer`/`Marble`/`Riff-Raff` (`BlindSelect`), `Perkeo` (`Shop` when consumables > 0), and `DNA`/`Sixth Sense`/`Mail`/`Mime` (`SelectingHand`).
  - Added [`_combat_symbolic_proposals`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/mcts.py#L517-L660) proposing exact `tactical_ctx[8:32]` plays, Hand-1 1-card `DNA`, Hand-1 solo-`6` `Sixth Sense`, Disc-1 1-card `Trading Card`, 4-card `Square Joker`, `Wee Joker` `2`s, smart `Purple Seal` + `Mail-In Rebate` discards (protecting `Blue Seal`, `Gold`, `Steel`, `Red Seal`, `Baron` Kings), `Ride the Bus` non-face saves, and `Obelisk` non-resetting `PLAY_*` verbs.
  - Added [`_validate_and_pack_symbolic`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/mcts.py#L663-L742) reusing [`HandMasker`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/models/hand_select.py#L119-L243) and `pack_allow` directly so all symbolic candidates respect Boss constraints (`The Psychic`, `Cerulean Bell`, `The Eye`, `The Mouth`) and produce bit-exact `pick_masks` for `distill_batch_loss` (`pick_CE`).
  - Preserved slot `0` strictly for `(greedy_a, greedy_picks)`, placed symbolic lines immediately after `0`, shielded `SKIP_BLIND` / `REROLL_BOSS` / utility `REORDER_JOKERS` / `_HIGH_PRIORITY_SHOP_IDS` (`BUY_*`, `REDEEM_*`, `OPEN_*`, `USE_CONS_*`, `PICK_*`, `END_SHOP`, `REROLL`, `SKIP_PACK`) from Gumbel crowding, and filled remaining slots up to `top_m` with other decoded verbs + stochastic samples.

### 3.2 Prior Smoothing, Q-Span Rescaling, & Search Control Flow ([`mcts.py`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/mcts.py#L172-L324), [`search.py`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/search.py#L261-L830))
- **Root Causes:**
  1. Legacy PPO priors around `-15` to `-25` on suppressed actions (like `SKIP_BLIND` after Phase 2 `reward_blind=1.0`, or solo-6 `PLAY`) overwhelmed `[0, 1]` `P(win)` differences in `(c_visit + max_n) * adv` during Sequential Halving (`sigma_transform`) and `improved_policy_from_q`.
  2. `BatchedSearchEngine.search_batch` returned `mode = None` whenever `greedy_a == _REORDER_ID`, and `_classify_state` ignored Boss `BlindSelect` states lacking `REROLL_BOSS` even when utility reorders applied.
  3. `risk_gate=True` short-circuited search whenever `cands[0]` cleared 8/8 gate worlds, even when trading away `Blue Seal`, `Gold Card`, `DNA`/`Sixth Sense`/`Trading Card`/`Square` triggers, or utility copy moves.
  4. Non-clearing timeout `0.25 * pv` in `_run_rollout_tasks` (`round` mode) could exceed a valid clear `(0.02 + 0.98 * pv)` on low-`P(win)` decks (`pv > 0.27`).
- **Upgrades:**
  - Added [`smooth_log_prior`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/mcts.py#L172-L187) (`prior_mix = 0.03`) and floored Q-span advantage normalization (`q_span_floor = 0.12`) across Sequential Halving in [`search.py`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/search.py#L781-L809) and [`improved_policy_from_q`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/mcts.py#L198-L324) (keeping `0.0` defaults in `mcts.py` for backwards-compatible unit callers and `0.03 / 0.12` defaults in `BatchedSearchEngine` & `ExItConfig`).
  - Removed `if ga == _REORDER_ID: mode = None` (safe because `mod.rs:1384` blocks repeated reorders via `jokers_reordered = true`), added utility-reorder detection in `_classify_state` on `BlindSelect`, added [`should_hold_risk_gate`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/mcts.py#L491-L514) guard during inference `risk_gate`, and fixed `round` timeout monotonicity to `(0.05 + 0.95 * pv)` vs `(0.04 * pv + 1e-3 * fr)`.

### 3.3 ExIt Replay Prioritization, Horizon Safety, & Critic Detection ([`ex_it.py`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/ex_it.py#L276-L360), [`config.py`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/config.py#L317-L343), [`eval.py`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/eval.py#L697-L720))
- Added `kl_prior` (`KL(pi_improved || probs_prior)`) to [`SearchResult`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/search.py#L156-L176) and replaced `ent_s * 0.1` in `ex_it.py` with `kl_b + 0.25 * abs(z_win_arr - v_b)` so true policy-shift discoveries (`SKIP_BLIND`, utility reorders, 1-card `Trading Card`/`Sixth Sense`) receive high replay priority.
- Increased `ExItConfig.max_steps_per_game` from `1200` to `3000` (matching `RLConfig`) and bootstrapped step-limit truncations with `tr[-1]["q"]` instead of corrupting `z_win = 0.0`.
- Extracted shared [`detect_critic_is_pwin`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/search.py#L41-L67) (inspecting `config.json`, `training/metrics/<run>/config.json`, and checkpoint `extra`/`cfg` metadata) and plumbed `critic_is_pwin`, `lp_prior_mix`, and `q_span_floor` through `Run95RoundSearch`, `evaluate_batched_search`, `evaluate_with_search`, `ex_it.py`, and `eval.py --search`.

### 3.4 Rust Simulator Audit & Preview Enhancements ([`order_mask.rs`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/balatro/order_mask.rs), [`tactical_preview.rs`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/balatro/tactical_preview.rs))
- Audited `order_mask.rs` and [`order_role.rs`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/joker/order_role.rs): confirmed `Special::Copies` (`Blueprint`, `Brainstorm`) sets `order_matters_anywhere = true` across all states and `SlicesRight`/`Acts`/`ActsWhenCopied` handle blind-start utility positioning; no masking bugs found.
- Updated `held_card_value` in `tactical_preview.rs` to weight `Mime`, `Red Seal` retriggers, `Baron` Kings, and `Shoot the Moon` Queens when breaking lethal ties, and ensured `shortlist_per_hand_type` shortlists a solo un-debuffed `6` into `tier2` on Hand 1 when `Sixth Sense` is active, plus 2 Rust unit tests (`held_value_accounts_for_baron_king_and_mime`, `sixth_sense_shortlists_solo_six_on_hand_one`).

---

## 4. Verification Summary (All Run Post-Final Edit)

1. **Controlled Scenario Comparison ([`tools/verify_search_upgrades.py`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/verify_search_upgrades.py) `--episodes 0`):**
   - [`rl_rl_run4_p2/best.pt`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/weights/rl_rl_run4_p2/best.pt): `in_cands=5/5`, `base_hits=1/5` -> **`search_hits=4/5`**:
     - `Trading Card Disc-1`: `DISCARD[7,4,6,5,3]` -> **`DISCARD[7]`** (`pi_tgt=1.00`, `q=0.548`)
     - `Sixth Sense Hand-1 (solo 6)`: `PLAY_FULL_HOUSE` -> **`PLAY[0]`** (`pi_tgt=1.00`, `kl=13.80`)
     - `Ante-1 Investment Skip`: `SELECT_BLIND[]` -> **`SKIP_BLIND[]`** (`pi_tgt=1.00`, `kl=13.95`)
     - `BlindSelect BP->Burglar`: `REORDER_JOKERS[0,2,1]` preserved (`pi_tgt=0.92`, `q=0.838`)
     - `DNA Hand-1`: candidate injected (`in_cands=True`); base policy sold `j_dna` directly (`SELL_JOKER_1[]`, `q=0.538` vs `$4` immediate sale with 0 other scoring jokers on Ante 2).
   - [`rl_phase3_pwin_v2/best.pt`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/weights/rl_phase3_pwin_v2/best.pt): `in_cands=5/5`, `base_hits=1/5` -> **`search_hits=3/5`** (`Sixth Sense` -> `PLAY[0]` `kl=12.77`, `Ante-1 Investment Skip` -> `SKIP_BLIND[]` `kl=12.27`, `BP->Burglar` `q=0.916`; `DNA Hand-1` stopped selling DNA and switched to `PLAY_PAIR`, `kl=3.80`).
   - *Throughput note:* A 15-game `evaluate_batched_search` run (`shop_search=True`) exceeded the 600s command timeout alongside live WSL GPU training (due to `<=200`-step shop rollouts across straggler winning runs when GPU is saturated); full-game `search_win` benchmark should be run once GPU is dedicated to Phase 4.
2. **Rust (`cargo test --release`) & Isolated Wheel Build:** All tests passed (`36` unit + `12` `cerulean_bell` + `3` `codes` + `17` `core_env` + `1` `infinite_score` + `50` `obs` + `6` `recordings` + `5` `reorder_mask` + `1` `softlock` + `4` `steamodded`, `0` failed, `0` skipped); `maturin build --release` wheel extracted to temp dir printed `ISOLATED_WHEEL_OK 8640 high_card_present: 1.0`.
3. **Python Suites (`test_phase2`, `test_phase3`, `test_phase4`):** Exit code `0`, all tests passed (`3/3`, `4/4`, `6/6`, including new [`test_symbolic_macro_candidates_and_utility_reorders`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/testing/test_phase4.py#L368-L558) and [`test_ex_it_end_to_end_cycle`](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/testing/test_phase4.py#L285-L343)).

---

## 5. Pre-Launch Checklist for Phase 4 Overnight

1. Stop `phase3_pwin_v2` in WSL, then reinstall the updated Rust wheel once no Python process has `antezero_sim` loaded:
   ```bash
   cd training/reinforcement/antezero_sim_rs && maturin develop --release && cd ../../..
   ```
2. Launch Phase 4 Expert Iteration with `--concurrent-games 128` and `--shop-horizon-blinds 2` for practical overnight cycle speed:
   ```bash
   python -u -m training.reinforcement.ex_it --name phase4_exit_v1 --weights training/weights/rl_phase3_pwin_v2/best.pt --cycles 12 --games-per-cycle 1024 --concurrent-games 128 --shop-horizon-blinds 2
   ```
