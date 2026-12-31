# Balatro Gold Stake Agent Comparison: Your Leg 2 vs. Friend's `142l` / `146` vs. Balatro University

**Date:** 2026-12-31  
**Visual Graphic:** [agent_vs_friend_jokers.png](file:///C:/Users/thatp/.gemini/antigravity/brain/baa5b584-ce54-48dd-a4d5-5d67232c88c6/agent_vs_friend_jokers.png) *(4800 × 5920 px, all 150 jokers, 4-way)*

---

## 1. Executive Summary & Benchmark Overview

| Agent | Architecture / Setup | Gold Stake Performance | Jokers / Game | Held / Game | `joker_filters` Status |
|---|---|---|---:|---:|---|
| **Balatro University (BU)** | Human benchmark (`495` Gold VODs) | **`98.8%`** A8 reach (`>98%` most decks, `~95%` Black) | `18.11` acq/g | `154.2` r/g | Human play (exact 1-card / 4-card / skip control) |
| **Your Agent (`Leg 2`)** | `d512×12L` (`43M`), `rolemat`, pure `0/1` `P(win)` (`T=64, λ=0.98`) | **`72.48%`** (`10k` balanced; `73.59%` `30k` `seed=300k`) | `17.17` acq/g | `131.2` r/g | **Dead in Leg 2** (`0.04%` share, `jmove_gate=-8.85`); unblocked in Leg 3 (`0.0057 -> 0.00091`) |
| **Friend `142l`** | `d384×8L`, `gae_lambda=0.8`, `930.6M` steps (`41,936` interval games) | **`56.85%`** (`8,010` Gold games, ante `6.957`) | `16.56` own/g | `71.8` b/g | **Live from scratch** (`sels=512`, `bias=-4.0`, `~1.8%` init) |
| **Friend `146`** | `d384×8L`, `gae_lambda=0.8`, `517.7M` steps (`21,715` interval games) | **`39.74%`** (`8,010` Gold games, ante `6.146`) | `14.66` own/g | `63.3` b/g | **Live from scratch** (`sels=512`, `bias=-4.0`) |

**Cross-Agent Correlations (All 150 Jokers):**
- **Buy%:** `r(Leg 2, 142l) = 0.946` | `r(Leg 2, BU) = 0.840` | `r(142l, BU) = 0.854`
- **Held / Game:** `r(Leg 2, 142l) = 0.938` | `r(Leg 2, BU) = 0.696` | `r(142l, BU) = 0.667`

> **Metric Parity Note:** BU and Your Leg 2 `Buy%` = `(joker_shop_bought + joker_pack_picked) / games` (includes same-shop rental churn on Leg 2). Friend `Buy%` = `runs_owned / interval_games` (unique runs). Held = `rounds / acq` (BU, Leg 2) vs. `blinds / runs` (Friend). Trigger% = per opportunity (BU, Leg 2) vs. per held ante (Friend).

---

## 2. The Core Finding: Why Friend's `joker_filters` Worked (and Why Ours Decayed)

Despite sitting **`15.6pp–32.7pp` lower in Gold Stake WR**, your friend's `142l` and `146` runs **dramatically outperform your Leg 2 agent on conditional/filterable joker execution**:

| Joker | BU Ref (Hit% / Buy%) | Your Leg 2 (Hit% / Buy%) | Friend `142l` (Trig% / Buy%) | Friend `146` (Trig% / Buy%) |
|---|---:|---:|---:|---:|
| **`Trading Card`** | `95.5%` / `18.2%` | **`0.6%`** / `3.3%` | **`68.1%`** / `5.7%` | **`80.5%`** / `7.6%` |
| **`Square Joker`** | `86.2%` / `13.1%` | **`16.6%`** / `9.2%` | **`43.8%`** / `10.9%` | `27.0%` / `8.8%` |
| **`Sixth Sense`** | `93.3%` / `8.5%` | **`0.0%`** / `3.8%` | **`34.7%`** / `4.6%` | **`36.6%`** / `5.4%` |
| **`Burnt Joker`** | *(43% shop buy)* / `9.3%` | *(missing in `joker_filters.rs`!)* / `5.9%` | **`88.2%`** / `7.2%` | **`82.1%`** / `4.6%` |
| **`Obelisk`** | `0.27/r` / `5.9%` | `0.10/r` (`203` rst) / `2.2%` | **`57.7%`** / `2.9%` | **`86.9%`** / `4.2%` |
| **`Brainstorm`** | `50.5%` shop / `10.5%` | **`17.6%` shop** / `4.0%` | **`91.5%`** / `9.9%` | `87.4%` / `6.5%` |
| **`DNA`** | **`84.8%`** / `8.5%` | **`0.9%`** / `2.5%` | **`5.1%`** / `2.1%` | **`4.2%`** / `1.9%` |
| **`Red Card`** | `1.50/r` / `18.2%` | `0.20/r` (`0%` skip) / `8.5%` | `7.4%` / `9.9%` | `6.9%` / `9.3%` |
| **`Ceremonial Dagger`** | `3.06/r` / `8.5%` | `0.28/r` / `2.1%` | `5.8%` / `2.5%` | `7.4%` / `2.2%` |
| **`Mail-In Rebate`** | `51.1%` / `37.4%` | **`95.5%`** / `34.6%` | `79.4%` / `28.1%` | `80.1%` / `24.6%` |

### Four Exact Code & RL Reasons Behind That Gap
1. **Our `joker_filters.rs` over-stuffed 34 jokers behind ONE global `jmove_gate(ro)`:**
   - [joker_filters.rs](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/balatro/joker_filters.rs) registers **34 jokers**, including ~24 common scoring jokers (`Photograph`, `ScaryFace`, `Smiley`, `SockAndBuskin`, `EvenSteven`, `OddTodd`, `Fibonacci`, `Hack`, `WalkieTalkie`, `Scholar`, `CardSharp`, `Bloodstone`, `Arrowhead`, `OnyxAgate`, `RoughGem`, `Mail`, `Baron`, `ShootTheMoon`, `ReservedParking`, etc.) that the policy *already* plays naturally without clicking a filter.
   - Because all 34 share **one scalar gate** (`self.jmove_gate = nn.Linear(d, 1)` in [policy.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/models/policy.py)), clicking `TRIGGER_JOKER` on common jokers is a wasted step on ~60% of hands — flooding `jmove_gate` with `100×` more neutral/negative gradients than `Trading`/`DNA`/`SixthSense`/`Square`. This directly explains why `act_jfilter_share` is decaying **`0.00566 -> 0.00091`** during our active Leg 3 run!
2. **`Joker::Burnt` is missing from our `joker_filters.rs`:**
   - Friend's `142l` triggers `Burnt Joker` in **`88.2%`** of held antes (`7.15%` buy, `6.57` blinds held) using `TRIGGER_JOKER` for the first-discard hand type. Our `joker_filters.rs` doesn't include `Joker::Burnt` at all.
3. **Shaped rewards (`gae_lambda=0.8`) vs. sparse `0/1` `P(win)` (`T=64, gae_lambda=0.98`):**
   - Friend's lower `gae_lambda=0.8` (plus shaped intermediate rewards) immediately credits `Trading Card` (`+$3`), `Sixth Sense` (Spectral), `Burnt` (`+1` hand level), and `Square` (`+4` chips).
   - **Crucial proof from `DNA`:** **Neither** agent cracked `DNA` (`0.9%` yours, `5.1%` `142l`, `4.2%` `146` vs. BU **`84.8%`**). Why? Because `DNA` *costs* a hand right now for a *multi-ante delayed payoff* (cloning a Glass/Steel/Red-Seal card pays off 3–10 rounds later) — which falls through the cracks of *both* `gae_lambda=0.8` (too myopic) and `T=64` sparse `0/1` (77% truncated).
4. **History:** Friend trained `joker_filters` **from scratch** (`bias=-4.0`), whereas we bolted it onto `jf_s1/s2` while the old `RustMaskGate` bug (`& ~filter_active`) was still active, killing `jmove_gate` to `-8.85` before Legs 1–2.

---

## 3. Where Your Agent Beats `142l` vs. Where Both RL Bots Diverge from BU

### Where Your Leg 2 Dominates `142l` (Driving Your `+15.6pp` WR Lead)
| Joker | Your Leg 2 Buy% | Friend `142l` Buy% | Δ (`L2 − 142l`) | BU Ref Buy% | Interpretation |
|---|---:|---:|---:|---:|---|
| `Chaos Clown` | `41.1%` | `30.2%` | **`+10.9pp`** | `35.8%` | Closer to BU; strong free-reroll econ (some rental churn) |
| `Hanging Chad` | `37.5%` | `27.8%` | **`+9.7pp`** | `33.7%` | S-tier common engine; Leg 2 holds `11.3r` vs `142l` `5.6b` |
| `Mime` | `16.1%` | `6.5%` | **`+9.7pp`** | `12.1%` | Huge Steel/Gold/Blue-seal value engine (`BU 12.1%`) |
| `Hallucination` | `34.7%` | `26.4%` | **`+8.3pp`** | `25.5%` | Strong Tarot generation + speculative rental usage |
| `Gros Michel` | `32.2%` | `24.4%` | **`+7.8pp`** | `29.9%` | Matches BU's A1–2 carry tempo |
| `Fortune Teller` | `36.5%` | `29.4%` | **`+7.2pp`** | `16.4%` | Pair-spam scaler (both RL bots > BU) |
| `Mail-In Rebate` | `34.6%` | `28.1%` | **`+6.5pp`** | `37.4%` | Near-BU ownership + `95.5%` discard hit rate |
| `Steel Joker` | `12.1%` | `6.8%` | **`+5.2pp`** | `4.4%` | Strong synergy with Leg 2's high Steel card count |

### Where Friend `142l` (or `146`) Beats Your Leg 2 & Moves Closer to BU
| Joker | Your Leg 2 Buy% | Friend `142l` Buy% | Δ (`L2 − 142l`) | BU Ref Buy% | Why It Matters |
|---|---:|---:|---:|---:|---|
| **`Brainstorm`** | `4.0%` | **`9.9%`** | **`-5.9pp`** | **`10.5%`** | **Massive blindspot!** `142l` matches BU (`91.5%` trig); Leg 2 is `<40%` of BU while `Blueprint` is tied (`12.6%` vs `12.0%`) |
| **`Burglar`** | `12.6%` | **`16.8%`** | `-4.2pp` | `12.7%` | `142l` triggers `94.3%` + copies well |
| **`Trading Card`** | `3.3%` | **`5.7%`** (`146`: `7.6%`) | `-2.4pp` | **`18.2%`** | `142l` triggers `68.1%` (`146`: `80.5%`) vs Leg 2 `0.6%` |
| **`Square Joker`** | `9.2%` | **`10.9%`** | `-1.7pp` | **`13.1%`** | `142l` triggers `43.8%` vs Leg 2 `16.6%` |
| **`Burnt Joker`** | `5.9%` | **`7.2%`** | `-1.3pp` | **`9.3%`** | `142l` triggers `88.2%` — missing in our `joker_filters.rs` |
| **`Sixth Sense`** | `3.8%` | **`4.6%`** | `-0.9pp` | **`8.5%`** | `142l` triggers `34.7%` vs Leg 2 `0.0%` |
| **`Obelisk`** | `2.2%` | **`2.9%`** (`146`: `4.2%`) | `-0.7pp` | **`5.9%`** | `142l` triggers `57.7%` (`146`: `86.9%`) |
| **`The Trio` / `The Family`** | `2.5%` / `2.5%` | `2.5%` / `2.2%` (`146`: **`7.9%` / `4.6%`**) | — | **`9.1%` / `8.5%`** | Friend `146` actually played 3oaK/4oaK (`88%` / `71%` trig!) before `142l` converged into Pair-spam |

### Shared Blindspots Where **Both** RL Agents Diverge from BU (`98.8%`)
- **Over-reliance on Pair-spam:** `Supernova` (`L2 34.2%`, `142l 34.0%` vs BU `21.6%`) and `Fortune Teller` (`36.5%`, `29.4%` vs BU `16.4%`).
- **Under-use of elite thin-deck / scaling / utility jokers:** `Trading Card` (`BU 18.2%` vs `3.3–5.7%`), `Red Card` (`BU 18.2%` vs `8.5–9.9%`), `DNA` (`BU 8.5%` vs `2.1–2.5%`), `Ceremonial Dagger` (`BU 8.5%` vs `2.1–2.5%`), `Sixth Sense` (`BU 8.5%` vs `3.8–4.6%`), `The Trio` (`BU 9.1%` vs `2.5%`), `The Family` (`BU 8.5%` vs `2.2–2.5%`).

---

## 4. Highest-Leverage Moves for Future Runs (Ranked by ROI)

### Priority 1 — Fix `joker_filters` Architecture & Roster (Direct Lesson from Friend `142l` + Live Leg 3 Decay)
**Why this is #1:** Friend's `142l`/`146` proved `TRIGGER_JOKER_i` unlocks `Trading (68–81%)`, `Burnt (88%)`, `Square (44%)`, `Sixth Sense (35%)`, and `Obelisk (58–87%)` cleanly inside PPO. Meanwhile, our Leg 3 `act_jfilter_share` is already decaying (`0.00566 -> 0.00091`) because 24 redundant common jokers pollute our single shared `jmove_gate(ro)`.

**Concrete surgical patch (zero `OBS_SIZE` change, ~1 hour eng):**
1. **Prune [joker_filters.rs](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/balatro/joker_filters.rs) from 34 jokers down to the ~12 non-obvious / exact-constraint jokers:**
   - **Keep:** `Dna`, `SixthSense`, `Trading`, `Square`, `Half`, `Obelisk`, `HitTheRoad`, `Castle`, `Faceless`, `RideTheBus`, `Blackboard`, `Trousers`.
   - **Add:** **`Joker::Burnt`** (first discard matches highest-value / target hand type — `88.2%` trig on `142l`!) and **`Joker::Vagabond`** (optional: play without breaking `$4`, or keep combat-focused).
   - **Remove from filter mask:** The ~22 common scoring jokers (`Photograph`, `ScaryFace`, `Smiley`, `SockAndBuskin`, `EvenSteven`, `OddTodd`, `Fibonacci`, `Hack`, `WalkieTalkie`, `Scholar`, `CardSharp`, `Bloodstone`, `Arrowhead`, `OnyxAgate`, `RoughGem`, `Ancient`, `Idol`, `Triboulet`, `MidasMask`, `Mail`, `Baron`, `ShootTheMoon`, `ReservedParking`, `Wee`) that the policy already executes naturally (`Mail` is `95.5%` without filters!).
2. **Replace the single global `jmove_gate(ro)` bottleneck with direct per-joker `TRIGGER_JOKER` logits** (or remove the shared gate when `joker_filters=True` so each joker token `verb_head[JOKER_FRONT_] @ joker_h[i]` competes directly against `PLAY`/`DISCARD`, initialized with bias `-3.5` per joker). That lets PPO drive `Trading`/`DNA`/`Burnt`/`SixthSense` to `80–95%` independently without any other joker dragging them down!

### Priority 2 — Refit `critic_detached_rolemat` on Leg 3 -> `<4s/g` Hybrid Search (`~81–83%+`) & Scaled ExIt
- **Immediate win (`~1h`):** Refit the detached critic on Leg 3 (`~75.5%` expected raw greedy). On `jf_s2` (`66.89%`), matched Hybrid Search added **`+6.50pp`** (`74.30%` @ `3.31s/g`); on Leg 3, this should immediately push into **`~81–83%+`** well inside your `<5s/run` laptop budget.
- **Scaled ExIt (`10k`-game pilot -> `25k–30k` if gate passes):** Our earlier `hybrid_shards_g1` failed (`+0.15pp`) only because `3,000` games (`115` overrides/deck) was `10×` too small AND the `RoleMat` stale-cache bug was active. Scaling to `10k -> 25k` games with `override_frac=0.25–0.30` + online student rollouts + `100M` PPO polish is the cleanest way to jump greedy WR by **`+3–5pp`** without burning `1B` pure-PPO steps.

### Priority 3 — Longer Rollout Horizon (`T = 128`, `512 × 128` or `1024 × 128`, `gae_lambda = 0.99`) Post-Cache-Fix
- Both your Leg 2 (`T=64`) and Friend `142l` (`gae_lambda=0.8`) failed on **`DNA` (`0.9%` / `5.1%` vs BU `84.8%`)**, **`Red Card`**, and **`4oaK` (`Trio`/`Family`)** because their payoff arrives **3–12 rounds later**.
- `T = 128` (at `512 × 128` or `1024 × 128`, keeping `d512` at `~4.2–4.5k sps` — NO `d768` throughput tank!) was never tested after the `RoleMat` fused-Adam cache fix and doubles the fraction of episodes completing inside a single rollout window.

### Priority 4 — Explicit Deck-Routed Experts (or Per-Deck LoRA) for Hard Decks
- Your bottom 4 decks (`b_black ~42%`, `b_nebula ~65%`, `b_plasma ~67%`, `b_anaglyph ~69%`) account for **~60% of all remaining losses** (`b_blue`/`b_yellow` are already `87–91%`).
- Because the deck is known at step 0, explicit deck-routed experts (or `~4 MB` per-deck LoRA adapters) eliminate gradient conflict (`b_plasma` vs `b_black`) with **zero inference overhead**.
- **Gate:** Run a **4-hour `b_black` specialist** from Leg 3 (post-cache-fix, with pruned `joker_filters` + `T=128`) -> if it jumps **`>= +4–5pp`** on `3,000g` fresh, train `b_plasma`, `b_nebula`, and `b_anaglyph` next.

### Priority 5 — Audit `Brainstorm` & `Red Card` After Leg 3 Finishes
- Run `tools/probe_mechanics.py` + a quick `Brainstorm` shop-buy/reorder check on Leg 3's final `750M` checkpoint:
  - Verify whether `rc_skip_gate` lifted `Red Card` from `0.20/r` toward BU's `1.50/r` (in the 25M pilot it already jumped `p_med: 0.00001 -> 0.11`, `greedy: 0% -> 3.3%`).
  - Verify whether our `structural_order_suboptimal` `Brainstorm` fix + mechanic pool lifted `Brainstorm` from `4.0%` (`17.6%` shop buy) toward Friend `142l`'s `9.9%` and BU's `10.5%`.
  - If `DNA` still stays `<10%` after Leg 3 + Priority 1 (`pruned per-joker joker_filters` + `T=128`), add a tiny **auxiliary `DNA` / `Trading` / `RedCard` trigger shaping or Search-guided ExIt arm** specifically for those multi-ante delayed-payoff jokers.
