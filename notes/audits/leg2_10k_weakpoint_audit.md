# Leg 2 Weak-Point Audit Report (`rl_d512_rolemat_v3_leg2_500m/ckpt.pt`)

> **Mission:** Push past Balatro University (BU) Gold Stake benchmarks — **>98% on most decks, ~95% on Black Deck** — currently at **73.59%** (`30,000g` fresh raw greedy, `seed=300000`; `b_black=39.25%`). This report audits **Leg 2** *before* launching Leg 3, cross-referencing a **10,000-game bot run** and **all 496 scraped BU seeds** against the **495 Gold Stake BU trajectories** in `output/prod/trajectories/`.
>
> **Status:** Finalized (with Human Comments & Recommended Training Plan Changes; awaiting user sign-off on Category A items before modifying `notes/training_plan.md` or launching Leg 3).

---

## 1. Executive Summary & Top Ranked Weak Points

| Evaluation | Games | Bot Gold WR | Notes |
|---|---:|---:|---|
| Leg 2 Benchmark (30k fresh, prior) | 30,000 | **73.59%** `[73.09%..74.09%]` | `seed=300000`, `b_black=39.25%` |
| **Bot 10k Weak-Point Audit** | 10,000 | **72.48%** `[71.60%..73.35%]` | `seed=500000`, `15.16 game/s`, `659.7s`, `b_black=43.93%` |
| **Bot on Scraped BU Gold Seeds** | 495 | **71.11%** (`352/495`) | **A1 Boss RNG Parity: `494/496` (`99.60%`)** |
| BU Gold Stake Reference (deck-skewed) | 495 | `~98%+` (6 pre-A8 losses) | `349` explicit A8 clears; ~140 A8 VODs truncate before final frame |

**The gap from `73.6%` to `>95–98%` is NOT uniform noise.** The audit uncovered **8 stark, structural, quantifiable failure modes** separating Leg 2 from Balatro University:

1. **Catastrophic Ante 1 Over-Skipping (`21.1%` vs `8.0%`, `2.64×` BU) & Tag Mispricing:**
   - In Ante 1, Bot skips **`tag_coupon` (`42.5%` vs `1.8%`), `tag_charm` (`42.3%` vs `5.7%`), `tag_foil` (`39.2%` vs `1.4%`), `tag_holo` (`38.2%` vs `1.6%`), `tag_polychrome` (`37.1%` vs `1.3%`), and `tag_skip` (`37.0%` vs `1.3%`)** — **`7×–28×` more often than BU** — while *under-skipping* `tag_investment` (`66.6%` vs `84.3%`).
   - Across the **140 lost BU seeds**, Bot skipped in A1 **`61` times (`43.6%`) vs BU `15` times (`10.7%`)** — and `51` of Bot's `62` A1 skips were low-survival non-Investment tags (`polychrome/skip/charm/coupon/foil/holo`) vs only `5` for BU.
   - Conversely, in **Antes 5–8**, Bot almost never skips (**`0.07%`** vs BU **`4.25%`**, **`60×` lower**), even on **Anaglyph Deck with `3+` Double Tags** (**`0.8%`** vs BU **`9.7%`**; `tag_negative` `6.1%` vs `41.2%`, `tag_economy` `8.6%` vs `55.6%`).
2. **Round 1 Survival Crisis (`10.0%` R1 loss on `b_black`, `36.5%` vs `62.2%` 1-hand clears):**
   - On **`b_black`**, **`67 / 667` (`10.0%`)** of ALL runs die on **Round 1 Small Blind** (BU: `0 / 64`). Overall R1 1-hand clears are `36.5%` (`3,649/10,000`) vs BU `62.2%` (`294/473`).
   - Verbose traces (`500184`, `9YEXLVDP`) show the policy breaking made Two Pairs / 4-card Flush draws with `d=0` to play 4-card High Cards (`15–48` chips) fishing for long-shot Flushes/Straights.
3. **Complete Blindness to 1-Card Utility/Trigger Jokers (`<1%` activation vs `85–96%` BU):**
   - **`j_dna`**: Bot triggers **`0.9%` (`2/213`, `0.004/r`)** vs BU **`84.8%` (`239/282`, `0.492/r`)** — **94× lower**.
   - **`j_trading`**: Bot triggers **`0.6%` (`1/179`, `0.001/r`)** vs BU **`95.5%` (`829/868`, `0.559/r`)** — **159× lower**.
   - **`j_sixth_sense`**: Bot triggers **`0.0%` (`0/92`, `0.000/r`)** vs BU **`93.3%` (`42/45`, `0.235/r`)**.
   - **`j_square`**: **`16.6%`** (`0.88/r`) vs BU **`86.2%`** (`7.73/r`).
   - Also severely under-scaled: **`j_red_card`** (`0.20/r` vs `1.50/r`), **`j_ceremonial`** (`0.28/r` vs `3.06/r`), **`j_wee`** (`1.11/r` vs `16.55/r`), **`j_runner`** (`3.30/r` vs `11.04/r`), **`j_hit_the_road`** (`0.07/r` vs `0.88/r`), **`j_obelisk`** (`0.10/r` with `203` resets in `952r` vs `0.27/r` with `17` resets in `507r`), **`j_glass`** (`0.03/r` vs `0.17/r`), and **`j_blueprint`/`j_brainstorm` utility copies** (`j_perkeo 0.0% vs 78.6%`, `j_marble 10.9% vs 80.0%`, `j_cartomancer 20.5% vs 92.2%`, `j_certificate 30.6% vs 90.7%`, `j_burglar 45.6% vs 97.4%`).
4. **Extreme `Pair` Mono-Build Collapse (`84.6%` Pair share at Ante 8, `0.0%` `c_mars`):**
   - At Ante 8, Bot plays **`Pair` `84.6%`** of the time (BU: `30.9%` Pair, `34.8%` HC, **`9.5%` 4oaK**, `6.5%` 2P, `4.4%` Straight, `3.4%` Flush, `1.9%` FHse, `1.2%` F5, `1.1%` 5oaK).
   - Mean hand levels at A8: Bot **`Pair=21.67`**, `4oaK=1.47`, `HC=3.62` vs BU **`Pair=8.44`**, **`4oaK=6.03`**, `HC=3.82`, `Straight=2.82`.
   - In Celestial Packs, Bot picks **`c_mercury` `98.7%` (`45,756/46,359`)** and **`c_mars` `0.0%` (`9/30,480`)** vs BU **`54.1%` / `46.3%`**! This explains why Bot *also* massively under-buys `j_family` (`-20.9%`), `j_trio` (`-20.9%`), `j_shortcut` (`-18.0%`), `j_baron` (`-17.1%`), `j_tribe` (`-10.0%`), `j_dna` (`-29.6%`), and `c_strength` (`-32.6%` shop).
5. **Deck Bloating Instead of Deck Fixing:**
   - By Ante 8, BU *thins* the deck to **`46.8` cards** (`max_suit_share=0.39`, `max_rank_cnt=9.9`), while Bot *bloats* to **`55.6` cards** (`+8.8` cards; `max_suit_share=0.33`, `max_rank_cnt=7.5`).
   - Bot over-picks **`c_familiar` (`55.1%` vs `15.6%`)**, **`c_grim` (`42.1%` vs `7.2%`)**, and **`c_incantation` (`32.7%` vs `3.8%`)** in Spectral Packs, while under-picking **`c_hanged_man` (`39.5%` vs `68.2%`)**, **`c_death` (`40.6%` vs `52.7%`)**, and **`c_strength` (`2.2%` vs `20.0%`)** in Arcana Packs!
6. **Weak Economy Compounding (`$25+` exit `53.2%` vs `69.2%`, `-$39` gap by A8):**
   - Shop entry cash lags BU at **every single Ante**: A1 `$11 vs $13`, A2 `$21 vs $27`, A3 `$33 vs $41`, A4 `$43 vs $52`, A5 `$50 vs $62`, A6 `$55 vs $76`, A7 `$56 vs $90`, A8 `$54 vs $93`.
   - Crucially, Bot *under-buys* key long-term economy/utility vouchers: **`v_glow_up` (`-59.7%`), `v_money_tree` (`-49.3%`), `v_observatory` (`-40.9%`), `v_retcon` (`-34.2%`), `v_omen_globe` (`-28.2%`), `v_overstock_plus` (`-27.9%`), `v_reroll_glut` (`-25.7%`), `v_seed_money` (`-18.1%`)** — and **over-buys `v_hieroglyph` (`+10.9%`, `23.4%` vs `12.5%`)**, which killed `VNTMS8ZD` (`b_black`) in Ante 1!
   - Also holds **fewer jokers** in A1–A2 (`A1: 0.63 vs 0.97`, `A2: 2.49 vs 3.15`) and churns `69.1%` of purchased rentals in the same shop (`39,059 / 56,485`).
7. **Shop/Voucher/Blind-Counterplay Blind Spots:**
   - Buys `v_hieroglyph` on `b_black` in A1 (`3 -> 2` hands left with only `j_mail[E]`).
   - Fails to sell `j_luchador` on `bl_final_vessel` (`8E5WQSE7`, while also rolling `$79 -> $0` right before the boss with `j_bull[E]`!).
   - Buys and immediately sells **non-rental** scoring jokers (`j_odd_todd` in `DFRKVJ9U`, `j_trading` in `SQS1KTFB`, `j_joker` in `H1LJ6MSB`), leaving empty slots and dying on the next blind.
   - `bl_big` (`40/140`) and `bl_small` (`27/140`) account for **`47.9%`** of Bot's losses on BU's seeds — nearly half of losses aren't even boss blinds.
8. **Under-Valuation of Tier-1 Late-Game Multipliers / Utility Staples:**
   - Severe shop under-buys: **`j_trading` (`-42.4%`)**, **`j_brainstorm` (`-33.0%`)**, **`j_dna` (`-29.6%`)**, **`j_diet_cola` (`-28.5%`)**, **`j_invisible` (`-23.2%`)**, **`j_obelisk` (`-22.2%`)**, **`j_lucky_cat` (`-22.0%`)**.
   - Massive over-buys on safe "win-more/survival-crutch" jokers: **`j_mr_bones` (`+49.2%`, `74.0%` vs `24.8%`)**, **`j_constellation` (`+37.5%`, `81.8%` vs `44.3%`)**, **`j_steel_joker` (`+31.5%`)**, **`j_blackboard` (`+31.0%`)**, **`j_baseball` (`+29.2%`)**, **`j_campfire` (`+29.0%`)**, **`j_fortune_teller` (`+27.3%`)**, **`j_card_sharp` (`+26.9%`)**.

---

## 2. Master Tracking List, Methodology & Audit Caveats

**Scripts & Artifacts Generated:**
- BU Reference (`495` Gold Stake VODs, `0` errors, `1` Blue Stake VOD skipped): [audit_bu_reference.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/audit_bu_reference.py) -> `tools/audit_leg2_bu_ref.json`
- Bot 10k Gold Stake (`seed=500000`, `n_envs=480`, `15.16 game/s`): [audit_bot_10k.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/audit_bot_10k.py) -> `tools/audit_leg2_bot_10k.json`
- BU Seeds Replay (`496` seeds, `99.60%` A1 Boss parity): [audit_bu_seeds.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/audit_bu_seeds.py) -> `tools/audit_leg2_bu_seeds.json`
- Cross-Reference Summary: [analyze_leg2_audit.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/analyze_leg2_audit.py) -> [audit_leg2_summary.txt](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/audit_leg2_summary.txt)

**Every metric tracked identically on both Bot & BU:**
1. All 150 jokers (shop buy/offer, Buffoon pick/offer, sold, rounds held) + 6 sticker buckets + perishable sell timing (`t=1` vs other vs expired) + rental same-shop churn + jokers held by ante.
2. All 52 consumables (22 Tarots, 12 Planets, 18 Spectrals): shop buy/buy_use, sell/(use+sell), pack pick/offer; all 15 normalized `(booster_type, size)` packs (`opened/game`, `skipped/opened`).
3. Activatable & scaling jokers: conditional hit rates (`j_dna`, `j_sixth_sense`, `j_trading`, `j_mail`, `j_vagabond`, `j_square`, `j_ride_the_bus`, `j_wee`, `j_blackboard`, `j_baron`, `j_invisible`), scaling gain/round-held across 25 scaling jokers + extra `jv` deltas, and Blueprint/Brainstorm utility copy rates (`j_burglar`, `j_cartomancer`, `j_certificate`, `j_marble`, `j_mime`, `j_perkeo`, `j_riff_raff`).
4. All 24 skip tags: overall, by ante (`A1`, `A2-4`, `A5-8`), Anaglyph vs non-Anaglyph, and Anaglyph by held Double Tags (`0, 1, 2, 3+`).
5. All 12 poker hand types by Ante (`A1..A8`) + mean hand levels at `A4` & `A8`.
6. Deck composition curve by Round (`R1..R22`) and Ante (`A1..A8`): total cards, all 8 enhancements, editions, all 4 seals, `max_suit_share`, `max_rank_cnt`, face cards, `perma_bonus`.
7. All 32 vouchers (`redeemed/offered`), economy curve (`entry $`, `exit $`, `$25+` exit rate on `A2+`, rerolls/shop, rerolls/game, loss `$`), Round 1 pacing (`1h/2h/3h/4h/5h/loss` by deck), Boss blind mortality (`28` bosses) & boss reroll rate, and card seal/enhancement tactical retention.

**Known Measurement Caveats (flagged transparently so no false conclusions leak in):**
- **BU Deck Skew:** `b_ghost=66`, `b_black=65`, `b_painted=57`, `b_zodiac=54` vs `b_green=12`, `b_checkered=15`, `b_red=17`, `b_plasma=17`. Both raw and equal-weight 15-deck balanced (`BUbal%`) rates are shown for key joker/sticker tables.
- **BU A8 Truncation:** ~140 BU Gold Stake VODs end at Ante 8 before OCR captures the final winning hand (`explicit_wins=349/495`, `pre_a8_loss=6`, `a8_boss_0hands_loss=7`). Treated as `BU_win_or_A8` when counting Bot losses.
- **BU `booster_offered` Denominator:** `observed_shop` is omitted on some BU `OPEN_PACK` steps, artificially inflating `opened/offered > 100%` in raw BU output. Boosters are compared via `opened/game` and `skipped/opened`.
- **`hand_level_mean` Bug (fixed):** `hand_level_cnt` used `defaultdict(int)` instead of `Counter()`, causing `.update()` to overwrite instead of sum during merge. Fixed in both scripts; BU values re-run cleanly (`23.2s`) and Bot values computed directly from un-merged `by_deck` entries.
- **`j_egg` / `j_gift` on Bot:** `audit_bot_10k.py` omitted `"extra_value"` from the delta loop (`0.000/r` is an audit omission, not a bot bug).
- **`lethal_play_misses` (`41,728 / 236,859 = 17.6%`):** Measures *any* play while `tactical_ctx[0]` says a lethal hand exists — heavily inflated by intentional non-lethal farming hands (e.g., playing Pair to hold Blue Seals/Gold cards/scale Green Joker) and should NOT be read as blunder rate without separating final-hand losses.
- **BU `c_hermit` / `c_temperance`:** `Bot c_hermit = 100.1%` reflects rare same-shop re-offer (e.g., Fool/shop reset) without leaving shop.

---

## 3. Full Cross-Referenced Tables (Bot 10k vs BU Gold Stake)

### 3.1 Per-Deck Winrates & Loss Ante Histogram

| Deck | Bot 10k WR | BU Seeds (`n`) | Bot on BU Seeds | Loss Ante Bucket (10k) | Count | Share |
|---|---:|---:|---:|---|---:|---:|
| **`b_black`** | **43.93%** (`293/667`) | 65 | `31/65` (`47.7%`) | A1 | 426 | 15.5% |
| **`b_nebula`** | **60.72%** (`405/667`) | 19 | `11/19` (`57.9%`) | A2 | 408 | 14.8% |
| **`b_erratic`** | **66.52%** (`443/666`) | 29 | `21/29` (`72.4%`) | A3 | 348 | 12.6% |
| **`b_plasma`** | **69.07%** (`460/666`) | 17 | `9/17` (`52.9%`) | A4 | 369 | 13.4% |
| **`b_anaglyph`** | **69.82%** (`465/666`) | 26 | `17/26` (`65.4%`) | A5 | 442 | 16.1% |
| `b_painted` | `71.92%` (`479/666`) | 57 | `43/57` (`75.4%`) | A6 | 361 | 13.1% |
| `b_checkered` | `73.46%` (`490/667`) | 15 | `10/15` (`66.7%`) | A7 | 195 | 7.1% |
| `b_green` | `74.21%` (`495/667`) | 12 | `9/12` (`75.0%`) | A8 | 203 | 7.4% |
| `b_abandoned` | `74.66%` (`498/667`) | 26 | `19/26` (`73.1%`) | **Total Losses** | **2,752** | **100%** |
| `b_red` | `74.81%` (`499/667`) | 17 | `8/17` (`47.1%`) | | | |
| `b_magic` | `75.11%` (`501/667`) | 30 | `25/30` (`83.3%`) | | | |
| `b_zodiac` | `78.98%` (`526/666`) | 54 | `48/54` (`88.9%`) | | | |
| `b_ghost` | `80.51%` (`537/667`) | 66 | `53/66` (`80.3%`) | | | |
| `b_yellow` | `85.61%` (`571/667`) | 32 | `27/32` (`84.4%`) | | | |
| `b_blue` | `87.86%` (`586/667`) | 30 | `21/30` (`70.0%`) | | | |

---

### 3.2 Joker Sticker Pickup Rates, Hygiene & Slot Curve

| Sticker | BU Shop% (`bal`) | Bot Shop% | Diff | BU Pack% | Bot Pack% | BU Rnd/g | Bot Rnd/g |
|---|---:|---:|---:|---:|---:|---:|---:|
| `clean` | 30.1% | 23.1% | -7.0% | 76.3% | 48.2% | 77.87 | 69.00 |
| `eternal` | 13.1% | 8.7% | -4.4% | 6.0% | 18.2% | 38.04 | 30.90 |
| `perishable` | 17.3% | 19.0% | +1.7% | 11.8% | 43.6% | 15.59 | 13.12 |
| `rental` (gross) | 17.2% | **33.5%** | **+16.2%** | 7.2% | 20.2% | 12.45 | 10.66 |
| `eternal+rental` | 10.7% | **4.0%** | **-6.7%** | 1.2% | 3.6% | 7.05 | 4.11 |
| `perishable+rental` | 15.8% | **30.6%** | **+14.8%** | 6.8% | 19.7% | 3.21 | 3.38 |

- **Rental Same-Shop Churn (buy $1 -> sell $1 immediately):** BU **`412/1,789` (`23.0%`)** vs Bot **`39,059/56,485` (`69.1%`)**!
- **Net-Kept Rental Rate (`total bought - churn` / total offered):** BU **`1,377/12,564` (`11.0%`)** vs Bot **`17,426/241,997` (`7.2%`)** — so once churn is stripped out, Bot actually *keeps* fewer rentals than BU (especially `eternal+rental` `4.0%` vs `10.7%`).
- **Perishable Hygiene (sold at `t=1` / sold other / expired):** BU `211 / 1,503 / 421` (`19.7%` expired) vs Bot `4,249 / 43,193 / 4,680` (`9.0%` expired — Bot actually dumps perishables *more* eagerly, sometimes too early as in `DFRKVJ9U`).
- **Avg Jokers Held by Ante (shop entry):**
  - **BU:** A1 `0.97` | A2 `3.15` | A3 `4.27` | A4 `4.73` | A5 `4.95` | A6 `5.09` | A7 `5.22` | A8 `5.34`
  - **Bot:** A1 **`0.63`** | A2 **`2.49`** | A3 `3.96` | A4 `4.63` | A5 `4.86` | A6 `4.96` | A7 `5.02` | A8 `5.08`

---

### 3.3 Joker Shop & Buffoon Pack Outliers

**Biggest Shop Under-Buys (`BU_off >= 25`, `Bot_off >= 200`):**

| Joker | BU% | BUbal% | Bot% | Diff | BU (`b/o`) | Bot (`b/o`) |
|---|---:|---:|---:|---:|---:|---:|
| **`j_trading`** | 50.7% | 51.2% | **8.3%** | **-42.4%** | `68/134` | `248/2983` |
| **`j_brainstorm`** | 50.5% | 50.3% | **17.6%** | **-33.0%** | `47/93` | `316/1798` |
| **`j_dna`** | 39.4% | 41.8% | **9.8%** | **-29.6%** | `37/94` | `179/1833` |
| **`j_diet_cola`** | 39.7% | 34.2% | **11.2%** | **-28.5%** | `54/136` | `319/2850` |
| **`j_invisible`** | 31.6% | 34.8% | **8.4%** | **-23.2%** | `30/95` | `153/1829` |
| **`j_obelisk`** | 29.5% | 31.2% | **7.4%** | **-22.2%** | `26/88` | `137/1860` |
| **`j_lucky_cat`** | 41.9% | 40.0% | **19.9%** | **-22.0%** | `39/93` | `386/1936` |
| `j_family` | 30.4% | 48.5% | 9.5% | -20.9% | `28/92` | `174/1822` |
| `j_trio` | 30.1% | 33.7% | 9.2% | -20.9% | `37/123` | `169/1832` |
| `j_shortcut` | 25.9% | 22.6% | 7.9% | -18.0% | `35/135` | `233/2937` |
| `j_troubadour` | 20.8% | 19.7% | 2.9% | -17.9% | `31/149` | `86/2996` |
| `j_glass` | 26.2% | 26.4% | 8.4% | -17.9% | `21/80` | `116/1384` |
| `j_baron` | 25.2% | 24.8% | 8.1% | -17.1% | `27/107` | `144/1774` |
| `j_burnt` | 43.0% | 46.8% | 26.3% | -16.7% | `40/93` | — |
| `j_stone` | 26.8% | 32.9% | 16.4% | -10.3% | `15/56` | `236/1435` |
| `j_tribe` | 18.1% | 18.3% | 8.1% | -10.0% | `17/94` | `153/1900` |
| `j_erosion` | 18.6% | 20.0% | 8.9% | -9.8% | `30/161` | `264/2972` |

*(Note: Buffoon Pack under-picks mirror this closely: `j_trading` `20.0% vs 84.6% (-64.6%)`, `j_diet_cola` `25.7% vs 63.2% (-37.5%)`, `j_ceremonial` `18.2% vs 53.3% (-35.2%)`, `j_square` `16.8% vs 48.6% (-31.9%)`, `j_dusk` `15.1% vs 43.8% (-28.6%)`, `j_gift` `47.6% vs 71.4% (-23.8%)`, `j_shortcut` `22.3% vs 46.2% (-23.8%)`, `j_trio` `26.7% vs 50.0% (-23.3%)`, `j_order` `25.8% vs 46.2% (-20.4%)`.)*

**Biggest Shop Over-Buys:**
`j_mr_bones` (**`+49.2%`**, `74.0% vs 24.8%`), `j_constellation` (`+37.5%`, `81.8% vs 44.3%`), `j_steel_joker` (`+31.5%`), `j_blackboard` (`+31.0%`), `j_baseball` (`+29.2%`), `j_campfire` (`+29.0%`), `j_fortune_teller` (`+27.3%`), `j_card_sharp` (`+26.9%`), `j_acrobat` (`+26.0%`), `j_duo` (`+25.7%`), `j_ramen` (`+24.1%`), `j_hologram` (`+22.2%`), `j_certificate` (`+22.0%`), `j_supernova` (`+19.4%`), `j_drivers_license` (`+18.9%`), `j_flash` (`+18.5%`), `j_cavendish` (`+18.4%`). *(Wait: gross over-buy rates on `j_mr_bones` / `j_campfire` / `j_fortune_teller` include some rental churn, but Buffoon Pack over-picks — which have no buy/sell loop — confirm real preference: `j_blackboard +44.7%`, `j_stencil +31.2%`, `j_duo +29.9%`, `j_constellation +28.3%`, `j_vampire +28.1%`, `j_mr_bones +27.8%`, `j_raised_fist +26.2%`, `j_fortune_teller +25.8%`.)*

---

### 3.4 Consumables & Booster Packs

**Category Totals (per game):**

| Category | BU used/g | BU sold/g | BU sell% | Bot used/g | Bot sold/g | Bot sell% |
|---|---:|---:|---:|---:|---:|---:|
| Tarot | 30.00 | 5.35 | 15.1% | 36.31 | 4.47 | 11.0% |
| Planet | 21.58 | 3.54 | 14.1% | 25.89 | 3.39 | 11.6% |
| Spectral | 1.46 | 0.10 | 6.5% | 2.05 | 0.02 | 0.9% |

**Standout Consumable Discrepancies:**
- **Shop Under-Buys:** `c_strength` (`21.4% vs 54.0%`, `-32.6%`), `c_aura` (`26.0% vs 56.2%`, `-30.2%`), `c_ankh` (`5.8% vs 32.3%`, `-26.5%`), `c_ectoplasm` (`23.1% vs 45.8%`, `-22.7%`), `c_wraith` (`1.6% vs 17.9%`, `-16.3%`), `c_ouija` (`0.0% vs 16.1%`), `c_hex` (`8.8% vs 23.3%`, `-14.6%`), `c_mars` (`22.4% vs 32.6%`, `-10.2%`).
- **Shop Over-Buys:** `c_mercury` (`97.9% vs 34.3%`, **`+63.6%`**), `c_familiar` (`78.9% vs 23.7%`, **`+55.2%`**), `c_empress` (`+43.7%`), `c_heirophant` (`+40.4%`), `c_wheel_of_fortune` (`91.5% vs 51.4%`, `+40.1%`), `c_judgement` (`+40.1%`), `c_temperance` (`99.6% vs 59.8%`, `+39.8%`), `c_chariot` (`89.3% vs 52.3%`, `+37.0%`), `c_high_priestess` (`+35.4%`), `c_hermit` (`100.1% vs 65.0%`, `+35.1%`). *(Note: `buy_use` is lower for Bot across the board — e.g., `c_hermit` `61% vs 88%`, `c_temperance` `66% vs 90%` — because Bot buys to inventory first to hold for `c_fool` or sell/use later? Actually worth checking whether holding `c_hermit`/`c_temperance` in inventory improves `j_campfire` or `c_fool` chains vs wastes slots.)*
- **Sell/(Use+Sell) Outliers:** `c_mars` (Bot sells **`55.2%`** vs BU **`5.3%`**, **`+49.9%`**!), `c_strength` (`39.0% vs 9.7%`, `+29.2%`), `c_sun` (`87.0% vs 69.0%`), `c_moon` (`20.7% vs 57.2%`, `-36.5%`), `c_world` (`30.6% vs 56.3%`, `-25.8%`), `c_empress` (`10.6% vs 34.4%`, `-23.8%`), `c_heirophant` (`12.7% vs 30.8%`), `c_earth` (`34.4% vs 20.1%`), `c_jupiter` (`32.1% vs 19.9%`).
- **Use-In-Pack (`Pick%`) Outliers:**
  - Under-picked: **`c_mars` (`0.0% vs 46.3%`, `-46.2%`)**, **`c_hanged_man` (`39.5% vs 68.2%`, `-28.7%`)**, **`c_aura` (`24.0% vs 52.2%`, `-28.3%`)**, **`c_soul` (`69.6% vs 90.6%`, `-21.0%` — skipping Soul 30% of the time?!)**, **`c_strength` (`2.2% vs 20.0%`)**, **`c_ectoplasm` (`29.3% vs 47.1%`)**, **`c_deja_vu` (`42.5% vs 58.5%`)**, **`c_death` (`40.6% vs 52.7%`)**, **`c_earth` (`7.9% vs 19.5%`)**, **`c_talisman` (`44.7% vs 56.9%`)**.
  - Over-picked: **`c_mercury` (`98.7% vs 54.1%`, `+44.6%`)**, **`c_familiar` (`55.1% vs 15.6%`, `+39.5%`)**, **`c_grim` (`42.1% vs 7.2%`, `+34.9%`)**, **`c_incantation` (`32.7% vs 3.8%`, `+29.0%`)**, **`c_chariot` (`48.5% vs 21.5%`)**, **`c_pluto` (`39.8% vs 20.5%`)**, **`c_emperor` (`67.2% vs 49.1%`)**, **`c_devil` (`34.2% vs 20.3%`)**.
- **Booster Packs (`opened/game` very similar; `skipped/opened` differs heavily on Standard/Buffoon):**
  - `arcana` skip: BU `3.6%` vs Bot **`0.0%` (`0/104,007`)**
  - `celestial` skip: BU `11.4%` vs Bot **`0.0%` (`0/79,218`)** *(probably skipping would feed `j_red_card`!)*
  - `spectral` skip: BU `11.7%` vs Bot `8.2%`
  - `standard` skip: BU **`49.2%`** vs Bot **`17.4%`** (major deck-bloat driver!)
  - `buffoon` skip: BU `33.1%` vs Bot `22.4%`

---

### 3.5 Activatable & Scaling Jokers + Blueprint/Brainstorm

**Conditional Hit Rates & Activations / Round Held:**

| Joker | Metric | BU | Bot | Gap |
|---|---|---:|---:|---:|
| **`j_dna`** | Hand 1, 1-card play | **84.8%** (`239/282`, `0.492/r`) | **0.9%** (`2/213`, `0.004/r`) | **-83.9pp (`94×` worse)** |
| **`j_sixth_sense`** | Hand 1, single `6` | **93.3%** (`42/45`, `0.235/r`) | **0.0%** (`0/92`, `0.000/r`) | **-93.3pp (zero!)** |
| **`j_trading`** | Disc 1, 1-card discard | **95.5%** (`829/868`, `0.559/r`) | **0.6%** (`1/179`, `0.001/r`) | **-94.9pp (`159×` worse)** |
| **`j_square`** | Exact 4-card play | **86.2%** (`2457/2850`) | **16.6%** (`814/4898`) | **-69.6pp** |
| `j_mail` | Discard matching rank | 51.1% (`0.669/r`) | **95.5%** (`0.779/r`) | **+44.4pp (Bot strong!)** |
| `j_vagabond` | Play w/ `<= $4` | 56.6% (`1.050/r`) | 47.8% (`0.771/r`) | -8.8pp |
| `j_baron` | Kings held on play | 85.0% (`221/260`) | 64.6% (`296/458`) | -20.4pp |
| `j_wee` | Avail `2`s played | 82.1% (`770/938`) | 58.4% (`326/558`) | -23.7pp |
| `j_blackboard` | Held all Spades/Clubs | 75.8% (`714/942`) | 64.2% (`24372/37965`) | -11.6pp |
| `j_invisible` | Sold at `>=2` rounds | 0.0% (`0/33`)* | 9.9% (`27/272`) | *BU state OCR gap |

**Blueprint / Brainstorm Utility Copy Rates:**
`j_perkeo`: **`0.0%` (`0/77`) vs `78.6%` (`11/14`)** | `j_marble`: **`10.9%` vs `80.0%`** | `j_cartomancer`: **`20.5%` vs `92.2%`** | `j_certificate`: **`30.6%` vs `90.7%`** | `j_burglar`: **`45.6%` vs `97.4%`** | `j_riff_raff`: `21.0%` vs `20.0%` | `j_mime` (lethal hold): Bot `20.7%` (`115/556`).

**Scaling Joker Gains / Round Held:**

| Joker (stat) | BU gain/r (rst) | Bot gain/r (rst) | Note |
|---|---:|---:|---|
| **`j_red_card`** (mult) | **1.497** (`0`) | **0.197** (`0`) | **`7.6×` worse** (never skips Arcana/Celestial packs!) |
| **`j_ceremonial`** (mult) | **3.063** (`0`) | **0.275** (`0`) | **`11.1×` worse** (doesn't feed junk jokers!) |
| **`j_wee`** (chips) | **16.550** (`0`) | **1.105** (`0`) | **`15.0×` worse** |
| **`j_square`** (chips) | **7.729** (`0`) | **0.881** (`0`) | **`8.8×` worse** |
| **`j_runner`** (chips) | **11.039** (`0`) | **3.304** (`0`) | `3.3×` worse (Pair bias) |
| **`j_hit_the_road`** (xMult) | **0.878** (`123`) | **0.071** (`62`) | **`12.4×` worse** |
| **`j_glass`** (xMult) | **0.173** (`0`) | **0.027** (`0`) | **`6.4×` worse** |
| **`j_obelisk`** (xMult) | **0.265** (`17`/507r) | **0.096** (`203`/952r) | **Resets `6.4×` more often per round held!** |
| `j_castle` (chips) | 10.964 | 6.232 | `1.8×` worse |
| `j_ride_the_bus` (mult) | 1.958 (`10`/1304r) | 1.320 (`703`/5731r) | Resets **`16×` more often per round held!** |
| `j_trousers` (mult) | 2.012 | 1.666 | Close |
| `j_green_joker` (mult) | 1.976 (`375`/1177r) | 2.135 (`20659`/33387r) | Bot scales slightly faster (`+2.14`) but discards more |
| `j_flash` (mult) | 2.932 | **3.366** | Bot strong |
| `j_constellation` (xMult) | 0.146 | **0.183** | Bot strong |
| `j_hologram` (xMult) | 0.156 | **0.165** | Bot strong |
| `j_campfire` (xMult) | 0.550 | **0.651** | Bot strong |
| `j_madness` (xMult) | 0.183 | **0.237** | Bot strong |
| `j_vampire` (xMult) | 0.156 | 0.113 | Close |
| `j_rocket` (payout) | 0.440 | 0.431 | Identical |
| `j_hiker` (perma) | n/a* | 21.559 | *BU state lacks perma delta |

---

### 3.6 Skip Tags: Overall, By Ante & Anaglyph Deck

- **Overall:** BU `4.4%` (`328/7539`) | Bot `4.8%` (`6971/144407`) — *looks* close until split by Ante!
- **By Ante Bucket:**
  - **A1:** BU **`7.99%` (`78/976`)** | Bot **`21.13%` (`4489/21248`)** (**`2.64×` higher!**)
  - **A2–4:** BU `3.29%` (`99/3007`) | Bot `4.15%` (`2437/58691`)
  - **A5–8:** BU **`4.25%` (`151/3556`)** | Bot **`0.07%` (`45/64468`)** (**`60×` lower!**)
- **Anaglyph Deck by Held Double Tags:**
  - `double_tags = 0`: BU `10.5%` (`8/76`) | Bot `16.9%` (`329/1950`)
  - `double_tags = 1`: BU `20.4%` (`19/93`) | Bot `23.9%` (`464/1945`)
  - `double_tags = 2`: BU `11.9%` (`7/59`) | Bot `10.7%` (`136/1275`)
  - **`double_tags = 3+`:** BU **`9.7%` (`17/176`)** | Bot **`0.8%` (`32/4229`)**!

| Tag | BU All% | Bot All% | BU Ana% | Bot Ana% | **BU A1%** | **Bot A1%** |
|---|---:|---:|---:|---:|---:|---:|
| **`tag_investment`** | 25.1% | 22.0% | 38.1% | 30.2% | **84.3%** | **66.6%** |
| **`tag_coupon`** | 2.6% | **12.6%** | 4.5% | 22.0% | **1.8%** | **42.5%** |
| **`tag_charm`** | 3.3% | **12.3%** | 12.5% | 20.8% | **5.7%** | **42.3%** |
| **`tag_foil`** | 2.3% | **10.6%** | 0.0% | 20.6% | **1.4%** | **39.2%** |
| **`tag_holo`** | 1.4% | **10.0%** | 0.0% | 17.9% | **1.6%** | **38.2%** |
| **`tag_polychrome`** | 0.6% | **10.3%** | 6.2% | 21.4% | **1.3%** | **37.1%** |
| **`tag_skip`** | 1.8% | **9.8%** | 5.3% | 18.7% | **1.3%** | **37.0%** |
| **`tag_negative`** | 8.7% | **0.7%** | **41.2%** | **6.1%** | n/a | 0.0% |
| **`tag_economy`** | 8.4% | **3.1%** | **55.6%** | **8.6%** | 0.0% | 9.0% |
| `tag_orbital` | 5.9% | 0.3% | 14.3% | 2.6% | n/a | 0.0% |
| `tag_handy` | 5.3% | 1.5% | 15.4% | 9.6% | 0.0% | 10.0% |
| `tag_meteor` | 4.3% | 0.6% | 6.2% | 5.0% | n/a | 0.0% |
| `tag_garbage` | 3.5% | 0.2% | 14.3% | 0.9% | n/a | 0.0% |
| `tag_buffoon` | 5.3% | 6.0% | 28.6% | 23.9% | n/a | 13.2% |
| `tag_top_up` | 4.7% | 3.7% | 25.0% | 10.2% | n/a | 10.3% |
| `tag_double` | 2.7% | 0.5% | 4.3% | 1.2% | 5.2% | 1.4% |
| `tag_d_six` | 2.8% | 0.4% | 5.3% | 0.7% | 4.2% | 1.5% |
| `tag_boss` | 2.9% | 0.5% | 0.0% | 1.9% | 2.7% | 1.4% |
| `tag_juggle` | 2.9% | 0.5% | 4.8% | 1.0% | 0.0% | 1.4% |

---

### 3.7 Hand-Type Distribution by Ante & Hand Levels

| Ante | BU Hand Shares | Bot Hand Shares |
|---|---|---|
| A1 | `Flush 26.3%`, `Pair 19.4%`, `HC 16.2%`, `Str 13.5%`, `2P 9.7%`, `FH 9.3%` | `Pair 30.1%`, `Flush 18.8%`, `2P 16.3%`, `FH 12.9%`, `Str 11.1%`, `HC 5.9%` |
| A2 | `Pair 33.9%`, `HC 24.8%`, `2P 11.5%`, `Flush 10.5%`, `Str 8.0%`, `FH 5.4%` | `Pair 56.2%`, `2P 14.8%`, `HC 9.3%`, `FH 6.2%`, `Str 5.6%`, `Flush 4.4%` |
| A4 | `Pair 37.3%`, `HC 31.8%`, `2P 10.8%`, `Str 5.4%`, `Flush 4.4%`, `4oaK 3.6%` | **`Pair 69.5%`**, `HC 14.3%`, `2P 10.3%`, `Str 2.1%`, `FH 1.4%`, `4oaK 0.3%` |
| A6 | `Pair 36.7%`, `HC 32.8%`, `2P 8.6%`, **`4oaK 6.2%`**, `Str 4.6%`, `Flush 3.4%` | **`Pair 79.9%`**, `HC 10.2%`, `2P 6.7%`, `Str 1.0%`, `FH 0.9%`, `4oaK 0.2%` |
| A8 | `HC 34.8%`, `Pair 30.9%`, **`4oaK 9.5%`**, `2P 6.5%`, `Str 4.4%`, `Flush 3.4%`, `FHse 1.9%`, `F5 1.2%`, `5oaK 1.1%` | **`Pair 84.6%`**, `HC 8.7%`, `2P 2.6%`, `Str 1.6%`, `Flush 1.3%`, `FH 0.9%`, `4oaK 0.1%` |

**Exact Mean Hand Levels (`BU / Bot`):**
- **A4:** `HC 0.92/1.46` | **`Pair 2.72/4.85`** | `2P 0.77/1.63` | `3oaK 0.45/1.09` | `Str 0.81/1.34` | `Flush 0.83/1.14` | `FH 0.72/1.20` | `4oaK 1.29/1.05` *(note: BU OCR only logs observed levels, baseline `1.0` can read `0.0` before first check, so relative ratios matter most)*
- **A8:** `HC 3.82/3.62` | **`Pair 8.44/21.67`** | `2P 2.16/2.82` | `3oaK 1.49/1.70` | `Str 2.82/2.39` | `Flush 2.19/2.00` | `FH 1.94/1.91` | **`4oaK 6.03/1.47`**

---

### 3.8 Deck Composition Curve (`BU / Bot`)

| Ante | Total | Enh (Any) | Lucky | Gold | Steel | Glass | Mult | Bonus | Seal (Any) | `suitMax` | `rankMax` | Faces |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A1 | `51.4 / 51.2` | `0.0 / 0.1` | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` | `0 / 0` | `0.00 / 0.00` | `0.26 / 0.27` | `4.2 / 4.2` | `11.3 / 11.2` |
| A3 | `51.0 / 51.9` | `2.0 / 2.7` | `0.5 / 0.7` | `0.7 / 0.7` | `0.1 / 0.3` | `0.1 / 0.1` | `0.2 / 0.4` | `0.3 / 0.3` | `0.76 / 0.87` | `0.28 / 0.28` | `5.1 / 5.0` | `11.5 / 11.6` |
| A5 | `50.0 / 54.0` | `7.8 / 10.1` | `1.7 / 2.2` | `2.1 / 2.3` | `0.8 / 1.4` | `0.7 / 0.5` | `0.8 / 1.3` | `1.0 / 1.4` | `3.01 / 3.74` | `0.32 / 0.30` | `6.8 / 6.2` | `11.9 / 12.8` |
| A8 | **`46.8 / 55.6`** | `16.6 / 22.0` | `3.6 / 3.9` | `3.7 / 4.1` | `2.7 / 4.4` | **`2.5 / 1.5`** | `1.2 / 3.0` | `1.5 / 3.1` | `6.63 / 8.27` | **`0.39 / 0.33`** | **`9.9 / 7.5`** | `12.5 / 14.6` |

*(Per-round checkpoints confirm the exact divergence: BU goes `51.4 (R1) -> 50.6 (R10) -> 48.7 (R19) -> 47.2 (R22)`; Bot goes `51.2 (R1) -> 53.4 (R10) -> 55.4 (R19) -> 55.6 (R22)`! Bot actually generates **more** total enhancements & seals via `c_familiar`/`c_grim`/`c_incantation` and `p_standard` packs, which adds junk cards and lowers concentration — destroying 4oaK/5oaK/Flush pivot odds.)*

---

### 3.9 Vouchers, Economy, Round 1 Pacing, Boss Mortality & Seals

- **Vouchers (biggest under-buys):** `v_glow_up` (`8.5% vs 68.2%`, `-59.7%`), `v_money_tree` (`7.8% vs 57.1%`, `-49.3%`), `v_observatory` (`0.9% vs 41.8%`, `-40.9%`), `v_retcon` (`4.7% vs 38.9%`, `-34.2%`), `v_omen_globe` (`5.1% vs 33.3%`, `-28.2%`), `v_overstock_plus` (`48.2% vs 76.1%`, `-27.9%`), `v_reroll_glut` (`52.9% vs 78.6%`, `-25.7%`), `v_palette` (`56.3% vs 80.0%`, `-23.7%`), `v_recyclomancy` (`61.7% vs 84.4%`, `-22.7%`), `v_seed_money` (`9.8% vs 27.9%`, `-18.1%`), `v_hone` (`9.0% vs 25.3%`, `-16.3%`), `v_crystal_ball` (`14.4% vs 27.8%`, `-13.3%`). **Over-buys:** **`v_hieroglyph` (`23.4% vs 12.5%`, `+10.9%`)**, `v_telescope` (`21.5% vs 15.0%`, `+6.6%`), `v_petroglyph` (`21.3% vs 16.4%`, `+4.9%`).
- **Economy:** `exit >= $25 (A2+)` = **`53.2%`** (`96,285/181,117`) vs BU **`69.2%`** (`6,240/9,018`). Rerolls/shop identical (`1.28` vs `1.28`), fewer total shops visited (`20.2` vs `23.5` due to skips & early deaths). Shop Entry `$` (`BU/Bot`): A1 `13/11`, A2 `27/21`, A3 `41/33`, A4 `52/43`, A5 `62/50`, A6 `76/55`, A7 `90/56`, A8 **`93/54`**.
- **Round 1 Small Blind Pacing (`1h / 2h / 3h+ / loss`):**
  - `b_black`: BU **`56% / 41% / 3% / 0%`** (`n=64`) vs Bot **`23% / 39% / 28% / 10.0%`** (`67` losses!)
  - `b_nebula`: BU `50% / 44% / 6% / 0%` vs Bot `27% / 35% / 35% / 3.0%`
  - `b_anaglyph`: BU `56% / 32% / 12% / 0%` vs Bot `23% / 40% / 34% / 2.7%`
  - `b_blue`: BU `60% / 30% / 10% / 0%` vs Bot `25% / 39% / 36% / 0.3%`
  - `b_red`: BU `71% / 24% / 6% / 0%` vs Bot `33% / 39% / 27% / 1.2%`
  - `b_painted`: BU `86% / 12% / 2% / 0%` vs Bot `47% / 41% / 12% / 0.0%`
  - `b_plasma`: BU `88% / 0% / 12% / 0%` vs Bot **`90% / 6% / 4% / 0.0%`**
- **Boss Mortality (Bot 10k, worst 8):** `bl_final_vessel` **`6.5%`**, `bl_needle` **`5.0%`**, `bl_eye` **`5.0%`**, `bl_wall` **`4.8%`**, `bl_flint` `3.1%`, `bl_fish` `2.6%`, `bl_pillar` `2.2%`, `bl_final_heart` `2.1%`. **Boss rerolls** (`v_directors_cut`/`v_retcon`): Bot **`6.4%`** (`500/7864`) vs BU **`10.7%`** (`54/505`).
- **Card Seal / Enhancement Tactical Retention:** Bot is **excellent** on `blue_all` (`95.4% vs 93.2%`), `blue_lethal` (`96.0% vs 100.0%`), `gold_lethal` (`92.2% vs 95.5%`), `steel_all` (`89.3% vs 81.9%`), and **`purple_disc` (`98.7% vs 79.9%`!)**; slightly weaker on `red_all` (`22.5% vs 32.9%` played).

---

## 4. BU-Seed Head-to-Head Analysis & Manual Case Studies

**Outcome Matrix (`495` Gold Stake BU seeds, `494/496` = `99.60%` A1 Boss parity):**
- `BU_win_or_A8 & Bot_win`: **`346`** | `BU_win_or_A8 & Bot_loss`: **`136`** (+ `4` `a8_0h_loss` = `140` Bot losses on A8-reaching seeds)
- `BU_preA8loss & Bot_win`: **`3`** (`WVNTT21J`, `UXS1G65E`, `JTNBZVE7`) | `BU_preA8loss & Bot_loss`: **`3`**
- **Bot Failure Stage on those `140` seeds:** `A1–2`: **`54`** (`38.6%`), `A3–5`: **`53`** (`37.9%`), `A6–8`: **`33`** (`23.6%`). **Non-boss blinds:** `bl_big=40`, `bl_small=27` (**`67/140 = 47.9%`!**).

**Concrete Verbose Trace Case Studies (replayed step-by-step in `BalatroEnv`):**
1. **`9YEXLVDP` (`b_anaglyph`, A1 `tag_polychrome` skip -> R1 Big Blind death `311/450`):** Bot skipped Small Blind for `tag_polychrome`, entered Big Blind jokerless with `$4`, then at `h=4, d=0` broke `AA 77` playing `['8S','JD','AC','7S']` (`16` chips) and at `h=3, d=0` broke both 4-Heart and 4-Diamond draws playing `['2D','QD','KD','TD']` (`15` chips). BU played Small Blind, took `Mad Joker` -> `Faceless Joker` -> won.
2. **`4A8I38BE` (`b_blue`, A1 `tag_holo` skip -> R1 Big Blind death `376/450`):** Same exact pattern — skipped Small Blind for `tag_holo`, died jokerless on Big Blind. BU played Small Blind -> `Fortune Teller` -> `Wraith` -> `The Family` -> won.
3. **`7BYQM9B2` (`b_anaglyph`, A1 `tag_skip` -> `bl_psychic` death `375/600`):** Skipped Small Blind for `$5` (`tag_skip`), took `j_zany` (3oaK) instead of `j_droll` (Flush) right before `bl_psychic`, then died playing `['3S','4C','8C','JS','KS']` (`15` chips).
4. **`VNTMS8ZD` (`b_black`, A1 `v_hieroglyph` -> 2 hands on `bl_head`, `114/200`):** With only `j_mail[E]` and `$10`, Bot redeemed **`v_hieroglyph`** in Shop 2 — cutting Black Deck from **3 hands down to 2 hands** with zero scoring joker! Died in Ante 0. BU skipped `v_hieroglyph`, took `Abstract Joker[E]` + `Rocket[E]` + `Grabber` -> won.
5. **`8E5WQSE7` (`b_ghost`, `j_luchador` unsold + `$79->$0` with `j_bull[E]` on `bl_final_vessel`):** Bot held **`j_luchador`** across all 4 hands of `bl_final_vessel` (`0/1,200,000`) while reordering jokers 7×, never selling `j_luchador` to reduce target to `400,000` — **AND** rerolled 8× in Shop 23 from `$79 -> $0`, destroying **`j_bull[E]`** (`-158` chips!) right before the boss. *(Note: it only scored `202,258`, so it would have still lost to `400k` after gutting `j_bull`.)*
6. **`DFRKVJ9U` (`b_red`, A3R6 `PK:j_odd_todd` immediately sold -> `bl_head` death `4552/6400`):** Bot picked `j_odd_todd` from a Buffoon Pack, rerolled down to `$8`, then **sold `j_odd_todd`** (instead of `j_ice_cream[P3]` or `j_joker[E]`) to buy `j_space`. BU kept `Odd Todd[E]` from A1R2 through A8 victory.
7. **`6JRG75VM` (`b_nebula`, A4R10 `j_triboulet` + rental churn -> `bl_fish` death `13,487/18,000`):** Holding `j_triboulet` + `j_photograph[R]`, Bot churned `j_jolly[R]` / `j_golden[P][R]` / `j_gros_michel[R]`, sold `j_bootstraps` and `j_pareidolia`, rolled down to `$12`, and played a 5-card garbage High Card (`512` chips) into face-down cards. BU held `Triboulet + Brainstorm[E] + Square[E] + Red Card[E] + Gift Card[E]` -> won.
8. **`500368` (`b_abandoned`, A3–A4 `j_dna` NEVER triggered):** Holding `j_dna` on Hand 1 for 5 consecutive rounds (`A3R6–A4R10`), Bot played `5, 4, 4, 2, 5` cards — never 1 card — even with `AS AH AC` / `TS TH TC` in hand, and sold `j_dna` mid-round on `A3R6`.
9. **`500184` (`b_black`, R1 Small Blind loss `63/300`):** With `d=0, h=3`, held `KH KC 7S 7C 6H 6C 4H 2H` and played `['7C','7S','KC','6C']` (`48` chips, breaking Two Pair!), then with `d=0, h=2` played `['9S','QD','TS','8S']` (`15` chips), then died on `h=1`.
10. **Self-inflicted empty-slot A1–2 deaths:** `SQS1KTFB` (`PK:j_trading`, sold immediately, died jokerless on A1R2 Big Blind), `H1LJ6MSB` (sold `j_joker` for `c_fool`, died jokerless A2R4), `P52QRB16` (bought `j_supernova[P][R]`, sold immediately, died `71/600` on `bl_goad`), `ZYS2XNBM` (bought `j_square[R]`, sold immediately, died on `bl_manacle` with empty slot).

---

## 5. Narrow List of Likely Benign Playstyle Differences

*(Kept strictly conservative — assuming divergence from BU is a leak unless clearly proven otherwise.)*
1. **`j_mail` Discard Hit Rate (`95.5%` Bot vs `51.1%` BU):** Bot plays Mail-In Rebate cleaner than BU in raw matching rate (though we should still watch that it doesn't greed Mail money when lethal/survival is at stake — see [`early_loss_human_audit.txt`](early_loss_human_audit.txt)).
2. **`purple_disc` (`98.7%` vs `79.9%`) & `steel_all` (`89.3%` vs `81.9%`):** Bot strictly outperforms or matches BU on Purple Seal discarding and Steel/Blue retention.
3. **`j_green_joker` (`+2.14/r` vs `+1.98/r`), `j_flash` (`+3.37/r` vs `+2.93/r`), `j_constellation` (`+0.183/r` vs `+0.146/r`), `j_campfire` (`+0.651/r` vs `+0.550/r`):** Valid high-consistency Pair-era scaling engine that got Bot from `60%` to `73.6%` — the bug is NOT using `Pair`, it's *refusing* to pivot off `Pair` or trigger `j_dna`/`j_trading`/`j_sixth_sense`/`j_square`/`4oaK` when the seed offers them!
4. **Skipping `v_magic_trick`, `v_planet_merchant`, `v_planet_tycoon` (`0.0%` Bot vs `0.5–1.3%` BU):** Optimal consensus.

---

## 6. First-Pass Improvement Ideas (No Changes Applied Yet)

*(Carefully distinguishing genuine RL/obs/representation fixes from risky hardcoding.)*

1. **More PPO alone (Leg 3) — What it *will* vs *won't* fix:**
   - **Will help:** Economy compounding (`$25+`, vouchers like `v_seed_money`/`v_overstock_plus`), reducing egregious A1 non-Investment skips, gradual Black Deck / Nebula climb (`~75–77%` realistic).
   - **Unlikely to fix alone (local optimum / exploration trap):** `j_dna` (`0.9%`), `j_trading` (`0.6%`), `j_sixth_sense` (`0.0%`), `j_perkeo` (`0.0%`), `c_mars` (`0.0%`!), `j_red_card` (`0.20/r`), `j_ceremonial` (`0.28/r`), and Anaglyph `3+` Double Tag holding (`0.8%`). Those policies sit at **zero visitation probability** under `ent=0.30` and greedy-like on-policy rollouts — PPO never discovers that 1-card play clones a card with DNA or 1-card discard deletes a card + pays `$3` with Trading Card if it plays `Pair` 99% of the time!
2. **Do NOT blindly hardcode Round 1 (nuance check!):**
   - Tempting idea: *"Write a fast Rust solver for Round 1."* **Problem:** As the user flagged, Round 1 has genuine strategic trade-offs! Optimizing purely for *P(win R1)* plays overly safe (e.g., dumping 3 hands instead of fishing for a 1-hand Flush/Straight), starving Shop 1 of `$2` extra cash — which matters hugely on `b_black` (tight econ + 3 hands) and interacts with the **upcoming Ante 1 Boss** (`bl_psychic`, `bl_needle`, `bl_flint`), **deck** (`b_yellow` doesn't need the extra `$2`; `b_black` desperately wants `$2` *without* losing 10% R1!), and **whether you plan to skip Big Blind**.
   - **Better approach:** (a) Audit whether `500184`/`9YEXLVDP` are **obs/action-space issues** (remember `PLAY` generic vs `PLAY_HIGH_CARD` — why did the bot play 4-card `PLAY` `15`-chip junk hands when `d=0`?) or **exploration deficit**, (b) test **value-conditioned / curriculum R1 starts + auxiliary `1h/2h/loss` scoring awareness**, OR a *soft* search/proposal arm rather than a rigid Round 1 rule.
3. **Why are `j_dna`, `j_trading`, `j_sixth_sense`, `j_square`, `j_obelisk`, `j_red_card`, `j_ceremonial` broken?**
   - **Check first (cheap engineering test!):** Do `j_dna`, `j_trading`, `j_sixth_sense`, `j_square` already have `joker_filters` / `TRIGGER_JOKER` entries, or did the policy simply stop emitting 1-card `HIGH_CARD`/`DISCARD` actions? If 1-card `DNA`/`Sixth`/`Trading` triggers are exposed clearly as discrete arms (`TRIGGER_JOKER`) — *not* forced overrides, just selectable zero-cost arms — RL can actually explore and discover their value without fighting combinatorics!
   - **For `c_mars` (`0.0%`), `j_red_card` (`0.20/r`), `j_ceremonial` (`0.28/r`), Anaglyph `3+` Double Tags:** Consider (a) **targeted scenario curriculum / off-policy replay** (seeded starts holding `j_dna`, `j_trading`, `j_sixth_sense`, `j_red_card`, `j_ceremonial`, `j_obelisk`, or `b_anaglyph` w/ `2+` Double Tags), (b) **small BU macro BC/KL warm-nudge *only* on high-confidence divergent decisions** (or off-policy Q-verified search arms), and (c) checking `v_hieroglyph` / `j_luchador` / `j_bull` reward/critic signal in short `200g` targeted probes.
4. **Rental Same-Shop Churn (`69.1%`):**
   - Harmless financially (`$1 -> $1`), **except** it wastes shop steps, pollutes `rental` buy stats, and correlates with erratic shop dumps (`6JRG75VM`, `P52QRB16`, `ZYS2XNBM`). A tiny step penalty (or masking buy-then-immediately-sell only if non-Campfire — careful, **do NOT mask** when `j_campfire` is held or when blocking a reroll duplicate is intended!) should be weighed carefully.
5. **Observation / Architecture check for `A1 skip`, `v_hieroglyph`, `j_luchador`, `j_bull`:**
   - All of these states **are already visible** in `OBS=9487` (`blind_tags`, `tags`, `vouchers`, `scalars[13]=hands_left`, `scalars[27]=boss`, `jokers`), which points squarely to **credit assignment & exploration** (multi-ante horizon for `tag_negative` on Anaglyph, `v_seed_money`/`v_money_tree`/`v_glow_up`, and `Pair -> 4oaK` pivots) rather than missing features — **though** we should double-check whether `b_black` + `v_hieroglyph` or `j_luchador` active-boss indicator is cleanly represented in `shop_preview` / `joker_preview`.

---

## 7. Specific Scenarios & Human (600h+) Oversight

1. **Ante 1 Small Blind Skip Policy (`tag_coupon` 42.5%, `tag_charm` 42.3%, `tag_foil` 39.2%, `tag_holo` 38.2%, `tag_polychrome` 37.1%, `tag_skip` 37.0% vs BU 1.3–5.7%):**
   - Example: **`9YEXLVDP` (`b_anaglyph`, A1 Boss = `bl_psychic`)** — Small Blind tag is `tag_polychrome`, Big Blind tag is `tag_economy`. Bot skips Small Blind -> enters Big Blind jokerless with `$4` -> dies `311/450`.
   - *Question:* In Gold Stake (especially on `b_black`, `b_anaglyph`, `b_nebula`, `b_blue`), are **any** of `coupon`, `charm`, `foil`, `holo`, `polychrome`, `speed/skip` ever worth skipping A1 Small Blind for — or is `tag_investment` (and rarely `tag_coupon` on certain decks/bosses?) basically the *only* A1 Small Blind skip?
   > **Human Comment:** Investment is nearly the only valid A1 skip. The rare exception is getting an exceptionally good Round 1 shop that gives confidence to beat the A1 Boss AND early Ante 2 with the current setup (you always want to see plenty of shops *before* you need them in case of unlucky shops), in which case a Big Blind skip into Boss (e.g., Charm Tag on Magic Deck with 2 Fools) can be considered. BU skips more often than strictly optimal due to gold-sticker farming (Completionist++) and experimenting with unique playstyles for fun.

2. **Round 1 Small Blind Risk vs Reward (`b_black` 10% R1 loss, `500184` & `9YEXLVDP`):**
   - Example **`500184` (`b_black`, A1R1, `0/300`, `h=3, d=2`)**: Starting hand `AD TD 7D 4H 4D 3C 2S 2H`. Bot discarded `7D 3C AD TD 2S` (keeping `4H 4D 2H` — chasing Full House/trips), then on `d=1` (`JC 6H 5C 5D 4H 4D 2H 2D`) discarded `JC 2D 5D 5C 4D`, then on `d=0` (`KH KC 7S 7C 6H 6C 4H 2H`) played `7C 7S KC 6C` (`48` chips!).
   - *Question:* On `b_black` Round 1 (`h=3, d=2`), what is the optimal general heuristic for balancing **1-hand clear (`+$2`)** vs **safe 2–3-hand clear (`0%` death)**? Specifically: when you start with `AD TD 7D 4H 4D 3C 2S 2H` (4 Diamonds + two low Pairs), do you chase the Diamond Flush immediately? And is **always guaranteeing a win** worth sacrificing `$1–2` on `b_black` specifically, vs other decks?
   > **Human Comment:** `500184` has four relatively high Diamonds (`AD TD 7D 4D`), so chasing the Flush is an easy choice. Because Black Deck specifically is risky (`-1` hand), preferring the safer two-hand-win line when available makes more sense than over-risking a 1-hand line. In general, discarding a large set of low cards of the same suit (when they won't score enough points) to dig for a higher suit is reasonable — though uncertain whether that trade-off holds as strictly on Black Deck.

3. **`v_hieroglyph` in Ante 1 (`VNTMS8ZD`, `b_black`, A1R2 Shop, `$10`):**
   - Bot has `j_mail[E]`, NO scoring joker, `v_hieroglyph` in voucher slot, `j_delayed_grat[E]` & `j_fortune_teller[E][R]` in shop, `p_celestial_normal_2` & `p_arcana_normal_3`. Bot bought `v_hieroglyph` (`$10 -> $0`, hands `3 -> 2`) and died `114/200` on `bl_head` at A0R3.
   - *Question:* Is `v_hieroglyph` in A1 **ever** right on `b_black` (or generally without scoring / `v_grabber`)? What makes `v_hieroglyph` (`23.4%` Bot vs `12.5%` BU) and `v_petroglyph` (`21.3%` vs `16.4%`) worth taking vs a trap?
   > **Human Comment:** `v_hieroglyph` *can* be right on Black Deck, but it is very risky because you already struggle to find the cards you need. In Ante 1 it is almost never worth taking unless you have an extraordinarily early win condition (e.g., Legendary + Blueprint). With strong deck fixing and high planet levels (`4oaK` or consistent Steel Queen draws for Shoot the Moon Pair/HC), you don't necessarily need all 3 hands. For the Pair-spam style both the bot and (to a lesser degree) BU rely on, `v_hieroglyph` shouldn't be taken unless it's a desperate last resort to survive the next round.

4. **Anaglyph Deck Double-Tag Cash-In Timing (`double_tags=3+`: Bot `0.8%` vs BU `9.7%`, `tag_negative` `6.1%` vs `41.2%`, `tag_economy` `8.6%` vs `55.6%`):**
   - Bot skips *more* aggressively early on Anaglyph (`double_tags=0`: `16.9%` vs `10.5%`; `double_tags=1`: `23.9%` vs `20.4%`), then almost *never* cashes in once it holds `3+` Double Tags!
   - *Question:* On Gold Stake Anaglyph, which tags are the **real** Double-Tag cash-in targets (e.g., `Negative`, `Economy`, `Investment`, `Voucher`, `Top-up`?) and what's the danger of `tag_negative` on Gold Stake (spawning Eternal/Rental/Perishable junk)?
   > **Human Comment:** Do *not* over-trust BU's late-game Anaglyph `tag_negative` rate — many players play Anaglyph normally (no extra skips) until A7–8 when victory is secure, then cash in `Negative Tag` for fun or Completionist++ gold stickers. Stacking Double Tags on **`Economy Tag`** (double money) past Ante 5 *is* genuinely very strong (`+$200` swing). Overall uncertain which other Anaglyph skips are strictly optimal.

5. **`Pair` Mono-Build (`84.6%` A8) vs `4oaK` (`0.1%` vs BU `9.5%`) / `c_mars` (`0.0%` vs `46.3%`):**
   - Is Bot's extreme `Pair` addiction actually leaving huge winrate on the table in the `73% -> 98%` range (e.g., when given early `j_dna`, `j_trading`, `j_family`, `j_trio`, `j_baron`, `c_strength`, `c_death`), OR is `Pair`-first with occasional pivots the right default Gold Stake backbone? When do *you* pivot off `Pair` into `4oaK` / `Straight` / `Flush` / `High Card`?
   > **Human Comment:** BU treats `4oaK` as a **background goal** while surviving on `Pair`. Only once the deck can very consistently draw `4oaK` (`~11–15` copies of one rank in a `~45`-card deck) AND `Mars` is high enough to outscore `Pair` does he pivot. `4oaK` is especially strong with Glass cards (more scored cards), retrigger builds, and higher base Mult scaling from `Mars` vs `Mercury` (amplifying `Photograph`, `Ancient Joker`, etc.).

6. **Early Empty-Slot / Immediate Joker Sells (`SQS1KTFB`, `H1LJ6MSB`, `DFRKVJ9U`, `P52QRB16`):**
   - In `DFRKVJ9U` (`b_red`, A3R6, `$8`, facing `bl_head` `6400`), Bot holds `j_ice_cream[P3](+75c)`, `j_mail[P4]`, `j_joker[E](+4)`, `j_shoot_the_moon[E]`, **`j_odd_todd`**, and sells **`j_odd_todd`** to buy `j_space`.
   - *Question:* In early-to-mid Gold Stake (A1–A3), is there **ever** a reason to pick `j_trading` / `j_odd_todd` / `j_supernova` and sell it in the exact same shop instead of keeping it (or selling `j_ice_cream[P3]`)?
   > **Human Comment:** Same-shop buy+sell is totally valid in **at least four scenarios**: (1) you took a card and then found a stronger replacement with full slots; (2) it's a `$1` rental (free buy/sell) held briefly while opening an Arcana Pack to gain `+$1` on `Temperance`; (3) clearing shop slots right before redeeming **`Overstock`**, which refills empty shop slots for a free extra reroll; (4) scaling **`Campfire`**. `Ice Cream` over `Odd Todd` (and vice versa) is heavily situational.

7. **`j_campfire` / Rental Churn (`69.1%` of rental buys sold same shop):**
   - You noted earlier that buy-and-sell rental churn is mostly harmless (`$1 -> $1`). Is there a sneaky upside we're forgetting (e.g., removing a joker from the shop pool before rerolling — wait, in Balatro once sold it *can* reappear unless held — vs just farming `j_campfire` / `$0` noise), or is it pure dead-action noise worth suppressing (when `j_campfire` isn't held)?
   > **Human Comment:** Immediate buy-and-sell has no upside or downside, **but speculative rental holding has strong upside**: since the `$3` fee only triggers at end of round, you can pick up `$1` rental `Hallucination` for the duration of a shop's packs then sell, or carry a rental `Mad Joker` into a blind for the option of a non-winning Two Pair (or discovering unexpected synergy like `8-Ball -> Judgement -> Shortcut` making a rental `Runner` suddenly worth keeping!). Clean up random immediate churning for compute/clarity if helpful, **but do not be heavy-handed punishing rental pickups** with explicit negative rewards.

8. **`c_hermit` / `c_temperance` Inventory Holding (`buy_use` `61%/66%` Bot vs `88%/90%` BU):**
   - Bot buys `c_hermit` (`100%`) and `c_temperance` (`99.6%`) just as reliably as BU, but clicks `BUY` to inventory ~35–40% of the time instead of `BUY_USE`. Is there any legitimate reason to hold `Hermit`/`Temperance` in a shop (e.g. `c_fool` order or waiting to buy `Egg`/jokers before `Temperance`, or holding `Hermit` while `j_vagabond` is active)?
   > **Human Comment:** Often valuable to hold `Hermit`/`Temperance` briefly to protect **`The Fool` ordering** (e.g., after using `Temperance`, open Tarot packs *before* Planet packs so a `Fool` copies `Temperance`/`Hermit` instead of a planet; similarly, skip middling Tarots like `High Priestess` or `Wheel` to preserve a `Death`/`Hermit` on `Fool`). However, holding them indefinitely across rerolls/packs causes **tarot-blocking** (without `Showman`, holding a card prevents another copy of equal EV from spawning).

9. **Late-Game Boss Prep & `j_bull` / `j_luchador` (`8E5WQSE7`, `b_ghost`, A8R23, `$79 -> $0` before `bl_final_vessel`):**
   - Bot held `j_green_joker(+47)`, `j_bull[E]`, `j_luchador`, `j_ramen(x1.87)`, `j_seeing_double[P5][R]` with `$79`, rerolled **8× down to `$0`** (losing `+158` chips from `j_bull`!), bought `c_justice`/`c_tower`/`c_mercury`, then entered `bl_final_vessel` and never sold `j_luchador`.
   - *Question:* Any nuance on holding `j_luchador` vs rolling down with `j_bull`, or is keeping `j_luchador` unsold on a `1.2M` Violet Vessel while broke pure credit-assignment failure?
   > **Human Comment:** Rolling down to `$0` to fish for a mult joker can rarely be justified, **but keeping `j_luchador` unsold at the expense of losing all your money — especially with `j_bull` — is indefensible.** Taking `j_luchador` speculatively is rarely good, especially late-game when a joker slot is precious.

10. **Deck Thinning vs `c_familiar` / `c_grim` / `c_incantation` (`55.1%/42.1%/32.7%` Bot vs `15.6%/7.2%/3.8%` BU):**
    - Bot bloats decks to **`55.6` cards** at A8 (BU: `46.8`) heavily via `Familiar`/`Grim`/`Incantation` + opening/taking `Standard` packs (`82.6%` kept vs BU `50.8%`). Are there specific cases (like `j_hologram` or `b_plasma` or `j_drivers_license` or desperately needing a scored card in A1–A2) where `Familiar`/`Grim`/`Incantation` are great — and when is taking them actively hurting consistency?
    > **Human Comment:** Under `Pair`-spam, deck bloat isn't fatal on its own (Pairs are easy to draw). The real cost of bloat is **diluting value generators** (Blue/Purple/Gold seals, Gold cards) and **blocking late pivots** (`4oaK`, Steel). Taking cards of your target rank can be worthwhile; **Gold, Blue, and Purple seals you don't yet have are almost always worth taking**; random enhanced cards without a seal/synergy shouldn't be taken without a concrete reason.

---

## 8. Code-Level Root-Cause Findings

Auditing the simulator and policy code directly against the 10k metrics and Leg 2 `metrics.csv` surfaced **three concrete root causes**:

1. **Dead `jmove_gate` / `joker_filters` (`act_jfilter_share = 0.000015 -> 0.000397`, effectively `0` greedy triggers in 10,000 games):**
   - [joker_filters.rs](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/balatro/joker_filters.rs) **already implements** exact zero-cost, zero-peeking AND-composed filters for **`Dna`, `SixthSense`, `Square`, `Half`, `Trading`, `Mail`, `HitTheRoad`, `Castle`, `Faceless`, `RideTheBus`, `Blackboard`, `Baron`, `ShootTheMoon`, `ReservedParking`, `Wee`, `EvenSteven`, `OddTodd`, `Fibonacci`, and `Hack`**.
   - However, when `joker_filters` was first migrated onto `jf_s2` ([io.py:372-383](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/models/io.py#L372-L383)), `jmove_gate.bias` was initialized to `-3.0` (`verb_head[JOKER_FRONT_] = 0`) *while the old `RustMaskGate` bug was still active*. That crushed `act_jfilter_share` to near-zero, and `distill_v2` inherited the dead gate — so across **1.08B steps (Leg 1 + Leg 2)**, the policy essentially never pressed `TRIGGER_JOKER` (`1.5e-5 -> 4.0e-4` stochastic in [metrics.csv](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/metrics/rl_d512_rolemat_v3_leg2_500m/metrics.csv))!
   - This directly explains why `j_dna` (`0.9%`), `j_trading` (`0.6%`), `j_sixth_sense` (`0.0%`), `j_square` (`16.6%`), `j_wee` (`1.11/r`), and `j_hit_the_road` (`0.07/r`) are catastrophically under-activated despite exact simulator support already existing.

2. **Leg 2 Is Actively Pruning A1 Over-Skipping on Its Own:**
   - In [metrics.csv](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/metrics/rl_d512_rolemat_v3_leg2_500m/metrics.csv), `skip_rate` fell monotonically from **`16.1%` (`u=1`) -> `5.3%` (`u=7630`)**. Pure PPO *does* have the gradient signal to eliminate reckless A1 skips (`coupon/charm/foil/holo/polychrome/skip`) once `anchor_kl_coef` isn't pinning it to an earlier checkpoint.

3. **Three Small Zero-Peeking Rust Observation Gaps (`OBS_SIZE=9487` preserved):**
   - **`Joker::Certificate` missing from copier check:** [shop_preview.rs:structural_order_suboptimal](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/balatro/shop_preview.rs#L61-L138) checks `Burglar`, `Cartomancer`, `Marble` (BlindSelect) and `Perkeo` (Shop), **but omits `Joker::Certificate`** (`copy j_certificate` was `30.6%` vs `90.7%` BU!).
   - **`discard_preview.rs` ignores card chip rank on flush targets:** [discard_preview.rs:171-180](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/balatro/discard_preview.rs#L171-L180) selects `best_suit` purely by `(held, outs)` without considering held-card chip sum — so it cannot distinguish chasing four high Diamonds (`AD TD 7D 4D`, as in `500184`) from four low cards that score poorly.
   - **`j_luchador` active-boss sell signal not surfaced in `SelectingHand`:** `joker_preview` runs via `BuildPreview` in shop/pack/blind_select, leaving no explicit in-round indicator that selling `j_luchador` immediately disables an active lethal boss (`bl_final_vessel`, `bl_plant`, `bl_needle`).

---

## 9. Issue-by-Issue Remediation Matrix & Recommended Training Plan Changes

### Category A — Fix Before Leg 3 (High-ROI, Surgical, Zero Hardcoding)

1. **Wake Up `joker_filters` (`unblock_joker_filters`):**
   - Unblock `jmove_gate` + `verb_head[JOKER_FRONT_]` (matching `unblock_skip_blind` in [io.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/models/io.py)) so `TRIGGER_JOKER` is actually sampled during rollouts (e.g., `~5–10%` when triggerable jokers like `Dna`, `Trading`, `SixthSense`, `Square`, `Wee`, `HitTheRoad`, `Baron`, `Blackboard`, `RideTheBus` are active).
   - **Why:** Fixes a dead action head without hardcoding *when* to trigger — RL still decides freely whether 1-card `DNA`/`Trading`/`SixthSense` beats playing a normal hand!
2. **Small Targeted Mechanic-Exposure Start-Pool Slice (`5–8%` reseeded starts, keeping `>= 92%` fresh runs):**
   - Respecting our prior `start_frac=0.50` lesson (which eroded A1–2 fresh survival), mix only **`5–8%`** curated reseeded starts covering zero-visitation/rare high-leverage regimes:
     - BU states holding `j_dna`, `j_trading`, `j_sixth_sense`, `j_square`, `j_red_card`, `j_ceremonial`, `j_obelisk`, or `j_perkeo + Blueprint/Brainstorm`.
     - `4oaK` / `c_mars`-pivoting BU boards (so `c_mars` escapes `0.0%` visitation and the policy learns the `Pair -> 4oaK` background-build crossover described in Human Comment #5).
     - `b_anaglyph` boards holding `2–3+` Double Tags (to discover A5+ **`tag_economy`** cash-in swings).
3. **Tiny Zero-Peeking Rust Obs Hygiene Upgrades (`OBS_SIZE=9487` preserved):**
   - Add `Joker::Certificate` to `structural_order_suboptimal` in [shop_preview.rs](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/balatro/shop_preview.rs).
   - Add held-card chip-sum tie-breaker/weighting to `best_suit` selection in [discard_preview.rs](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/balatro/discard_preview.rs).
   - Surface a binary `j_luchador` active-boss-disable indicator in `SelectingHand` (`macro_ctx`/`tactical_ctx` or `joker_econ` spare slot without breaking `OBS_SIZE`).
4. **Leg 3 Schedule Fixes (`750M` steps, `~46h` at `4,524 sps`):**
   - Lower `--anchor-kl-coef` **`0.006 -> 0.001`** (Legs 1 & 2 wasted their first ~250M steps pinned at `0.015`).
   - Continue entropy smoothly: `--ent-target 0.33 -> 0.26`, `--ent-coef 0.0003`, `--ent-coef-max 0.0010`.
   - `--lr 2.5e-6 -> 8e-7` over `11,000` updates, `--seed 3`, keeping `b_black` at `4×` (or bumping to `5×`).

### Category B — Let More PPO (Leg 3) Handle Naturally (Do Not Overcomplicate)

- Finishing **A1 non-Investment skip pruning** (`16.1% -> 5.3%` already moving strongly in Leg 2; watch for `~2–3%` in Leg 3).
- **Economy compounding** (`$25+` exit `53.2% -> 65%+`, `v_seed_money`, `v_money_tree`, `v_overstock_plus`, `v_reroll_glut`, `v_glow_up`).
- **`v_hieroglyph` A1 over-buying** & **early empty-slot sells** (`SQS1KTFB`, `H1LJ6MSB`, `P52QRB16`, `ZYS2XNBM`).
- **`b_black` Round 1 survival:** Track whether `b_black` R1 loss drops from `10.0%` -> `<3%` during Leg 3; escalate to R1-weighted starts or search only if it stays `> 4%`.

### Category C — Explicitly DO NOT Hardcode or Over-Penalize (Per Human Nuance)

- **No hardcoded Round 1 solver:** `1h (+$2)` vs safe `2–3h` clear depends on deck (`b_black` vs `b_yellow`), upcoming boss, tags, and hand chips.
- **No blanket rental buy/sell or same-shop-sell penalty:** Protects speculative rental holding (`Hallucination` for packs, `Mad Joker` for non-winning hands, unexpected synergies), `+$1` rental `Temperance`, clearing shop slots before `Overstock`, and `Campfire` scaling.
- **No forced `BUY_USE` on `Hermit`/`Temperance`:** Protects `The Fool` ordering (open Tarot packs before Planet packs after `Temperance`).
- **No hard ban on `v_hieroglyph`:** Valid on strong deck-fixed/high-planet builds (`4oaK`, Steel Queen `Shoot the Moon`) or as a desperate last resort.
- **Ignore BU's Anaglyph `tag_negative` gap (`41.2%` vs `6.1%`):** Heavily skewed by Completionist++ gold-sticker farming / fun runs; focus Anaglyph evaluation on **`tag_economy`** cash-ins instead.

### Category D — Post-Leg-3 Roadmap (`76–78%` -> `85%` -> `>95–98%`)

1. **Refit `critic_detached_rolemat` on Leg 3 -> `<4s/g` Hybrid Search:** Prior Hybrid Search added `+6.5pp` (`67.8% -> 74.3%`) on `jf_s2`. On a `76–78%` Leg 3 policy, this should immediately push into the **`82–85%+`** range while staying under the `<5s/run` laptop budget.
2. **Scalable Search-Guided Policy Improvement (`15k–30k` shards / online ExIt):** Target the hardest multi-ante macro pivots (`Pair -> 4oaK` crossover, Anaglyph `Economy` stacks, late boss prep, `b_black` A1–3) where sparse `0/1` PPO has very long credit-assignment lag.
3. **Capacity / Horizon Upgrade (`d768` / `T=128` / cross-shop memory):** Once `d512` Leg 3 plateaus (`< +1.5pp` per `500M`), scale capacity or rollout horizon to close the final gap toward `>95–98%`.

