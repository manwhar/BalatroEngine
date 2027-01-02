# Balatro Engine — Superhuman RL & Search Training Plan (Revamped)

> [!CAUTION]
> **PROJECT MISSION (NON-NEGOTIABLE PRIORITY FOR ALL AGENTS):**
> The ultimate goal of this project is **genuinely superhuman play: `90%+` Gold Stake winrate across ALL 15 decks (including Black Deck `b_black`)**.
> Every agent working in this repository MUST treat **`90%+` across all 15 decks** as the overriding priority on every decision:
> - **Do not** chase marginal `+0.5%` noise or run extra cycles on dead-end optimization loops once a kill gate trips.
> - **Do not** soften gates or celebrate `~60%` plateaus. Honor every pass/kill criterion strictly.
> - **Always** ask whether the current experiment actually addresses the structural bottlenecks blocking `90%+` (observation blind spots, discard/combat expressivity, Black Deck Ante 1–3 survival, credit assignment, and multi-step search).

**Current Baseline:** Best verified fresh Gold Stake (`seed=300000`) raw greedy checkpoint is **`training/weights/rl_d512_rolemat_v3_leg3_750m/ckpt.pt` (`75.29%` `[75.02%..75.55%]` on `100,000g`, `mean_ante=7.80`, `blinds=21.30`, `b_black=41.76%`, stopped cleanly at `u=9,546` / `625.61M` steps)**. Prior `30,000g` milestones: `rl_d512_rolemat_v3_leg2_500m/ckpt.pt` (`73.59%`, `b_black=39.25%`), `rl_d512_rolemat_v3_leg1_500m/ckpt.pt` (`71.31%`), `rl_d512_rolemat_v3_fixed/ckpt.pt` (`68.17%`), `rl_d512_rolemat_jf_s2/ckpt.pt` (`66.89%` raw; **`74.30%` `[71.50%..76.91%]` paired `1,000g` Hybrid Search @ `3.31s/g`**), `rl_d512_rolemat_v1/ckpt.pt` (`66.34%`). **Mission Benchmark:** Balatro University (BU) Gold Stake **`>98%` on most decks, `~95%` on Black Deck**. Previous same-origin base: `rl_mgt_dapo_v1/best.pt` (`60.49%` `[59.94%..61.05%]`, `b_black=24.50%`). Previous 10k leader: `exit_macro_exit_v4_econ/best.pt` (`61.50%` assisted / `61.02%` raw, `30,000g` raw `60.92%`). Recent verified evaluations (`seed=300000`):
- `vine_vine_stage2_h0_v1/last.pt` (`10,000g` fresh): **`61.36%` `[60.40%..62.31%]`**, `b_black 24.29%`, `A1=543`.
- `rl_crn_dapo_v1/best.pt` (`10,000g` fresh, raw, 15 updates): **`60.13%` `[59.17%..61.09%]`**, `ante=7.05`, **`b_black 28.79% (+4.50pp)`**, `A1=556` (`b_black A1=130`).
- `rl_crn_dapo_v2b/ckpt.pt` (`10,000g` fresh, raw, 77 updates, `SKIP_BLIND`/`REROLL_BOSS` unblocked + `sell_ent_mask` + `candidates.rs`): **`59.66%` `[58.69%..60.62%]`**, `ante=7.02`, `b_black 24.89%`. BU val audit (`tools/crn_dapo_v2b_bu_audit.json`): `top1 40.37%->40.65%`, `top3 74.60%->75.01%`, `mean_nll 5.090->4.828`, `SKIP_BLIND prob 1e-29 -> 2.20%`, `REROLL_BOSS prob 1e-42 -> 1.88e-8`.
- `combat_p2_v2` (fixed `DirectCombatSetScorer`, unfrozen top-2): **`58.12%` `[57.15%..59.08%]`** (`10,000g`). **REJECTED via controlled phase-split `10,000g` A/B (`tools/phasesplit_v4econ_p2v2_a1_10000.json`):** `Macro(v4_econ) + Combat(p2_v2, Ante 1 only)` scored **`59.77%` `[58.81%..60.73%]`**, `ante=7.00`, `b_black=23.39%`, `A1=582` (`-1.25pp` vs `v4_econ` raw `61.02%`, `A1=574`). Drop `DirectCombatSetScorer` mean-pool head.
- `combat_p2_v3` (frozen trunk, `lp_arms_cond` fix, balanced `p_probe`, 12 cycles): killed at `56.5%` (`8,457/10,000`).
- `rl_bblack_s8_crn_dapo_v1/best.pt` (`u24`, stopped early due to pre-fix `30.5 GB` RAM swap leak; `3,000g` fresh `b_black` `seed=300000`): **`26.13%` raw** (`784/3,000`, `A1=710`, `A2=467`) vs **`24.63%` solver** (`739/3,000`, `A1=621 (-12.5%)`, `A2=508`) vs base `v4_econ` **`25.53%` solver** (`766/3,000`, `A1=656`).
- **BREAKTHROUGH (`tools/gate_ibrl_bumacrov2_300.json`, paired `300g`, `seed=100000`, PURE MACRO `round=0`):** `exit_macro_exit_v4_econ/best.pt` + **clean `CASH_OUT`-fixed `bc_bu_macro_v2/best.pt` IBRL proposer** + `E=5` LCB critic (`beta=0.5`, `arms=5`, `K1=8->K2=32`, `H=1`, `max_ante=5`, `ent=0.70`, `min_margin=0.03`, `se_mult=1.0`, `max_per_game=12`) jumped **`59.33% -> 66.67%` (`+7.34pp`, `~3.1σ`!)** at **`3.96s/game`**, `mean_ante 7.05 -> 7.43`, `blinds 20.09 -> 21.01`, `overrides=271` (`0.90/g`, `8.2%`), **`b_black 30->45% (+15pp)`, `b_nebula 30->55% (+25pp)`, `b_painted 60->85% (+25pp)`, `b_anaglyph 50->70% (+20pp)`, `b_plasma 50->65% (+15pp)`, `b_checkered 60->75% (+15pp)`**.
- **Standard eval protocol:** Always use **`30,000g` fresh (`seed=300000`)** for non-search greedy evaluations (`±0.55pp` 95% CI, updated per user request for precision & overnight limit conservation).

Target milestones on the path to **`90%+`**: **`70%–75%+`** raw greedy (`50%–60%+` `b_black`) -> **`82%+` unassisted / `88%–92%+` with bounded `<5s/g` Search (`75%–85%+` `b_black`)**.

> [!IMPORTANT]
> **Strategic Revamp Executive Summary (Audit of Pure PPO, E3 Benchmark & BU Asset):**
> 1. **Pure On-Policy CRN PPO on Sparse Binary `P(win)` Is Tapped Out (`~60%–62%`):** Across `e1` (`133M`), `e1b` (`162M`), `e2a_v1` (`81M`), and `e2a_v2` (`241.9M`) — **`600M+` RL steps** — 5,000-game Gold Stake WR barely moved past `e0b` (`58.72%` 5k raw; `61.47%` 1.5k raw), while `e2a_crn_v2` steadily degraded (`eval_g` `61.7% -> 56.0%`, `win_fresh` `54.9% -> 45.6%`, `ent` `0.375 -> 0.250`, `act_jmove_share` tripled `1.2% -> 3.8%`). **Stop burning hundreds of millions of pure PPO steps** — 4 concrete code bugs caused `e2a_v2`'s collapse (§1.2), and sparse terminal `P(win)` cannot break the Ante 1–6 macro exploration barrier alone.
> 2. **E3 1-Blind `POST_BLIND` ExIt FAILS the Macro Go/No-Go Gate (§2 — Verdict: NO-GO on `ex_it.py` as-is):** On the 300g paired benchmark ([e3_search_300_eval.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/weights/rl_d512_e2a_crn_v1/e3_search_300_eval.json)), E3 Search beat Greedy by **`+3.67%`** (`61.67%` vs `58.00%`) at **`6.76s/game`** (`>2×` slower than `<=2–3s/g`). Ablations prove **almost all of that gain came from Combat Round MCTS (`+5.33%` round-only on 150g)**, while 1-blind `POST_BLIND` shop lookahead was near-zero (`+0.66%`) or negative (`-3.33%` under `verify=2` due to critic Goodharting), AND `ex_it.py`'s `_interleaved_ppo_tune` still drops back to truncated `T=64` PPO. Distilling E3 as-is will stall at **`64%–68%` greedy (`68%–71%` search)**. Keep E3's bugfixes, `probe_children`, and unforced combat MCTS arms, and **pivot directly to Steps A -> B -> C**.
> 3. **Critic Ceiling Math (`mc_r2 ~ 0.50–0.56` -> Why `shop_rmse = 0.270` STILL Hides `~9pp` Error, §1.3):** Because unseen future shops/bosses create an irreducible Bayes noise floor on single binary `{0,1}` draws (`mc_r2* ~ 0.58–0.63`; shop `RMSE* ~ 0.255`), `shop_rmse = 0.270` (`ENS(4) = 0.2685`) STILL leaves **`σ_err ≈ 0.089` (8.9pp true critic error)** — **`2–5×` larger than shop action deltas (`0.01–0.04`)**! Replace broken single-draw `mc_r2 >= 0.62` gates with a **200-state Multi-Rollout Critic Benchmark (`M=16–32` CRN rollouts)** measuring `RMSE(V_hat, R_bar_M)` and pairwise `ΔV` accuracy.
> 4. **Untapped Asset — `496` Balatro University Runs (`output/prod/trajectories/`):** `495` Gold Stake + `1` Blue Stake (`490/496` reach Ante `>= 8`, `65` Black Deck runs, `172,064` compiled steps) have never been re-encoded to `OBS=9343` or used since `bc_run3`. We must fix **5 schema/CV-hydration bugs** first (§3 Step A), **NEVER train the critic on BU's `98.8%` win labels** (policy mismatch + CV shortcut overfitting), and **NEVER mix constant `5–15%` BU CE into long RL runs** (`87–261` effective epochs = total memorization on `75,381` Shop/Pack/BS steps); instead use a **Frozen Early-Stopped (Epoch 3–4) BU Macro Teacher `π_BU` + on-policy KL anchor** (§3 Step B) paired with **Selective Full-Run CRN Rollout VinePPO (`K=4–8`, `5.91s/g`, zero Winner's Curse)** and **unbiased Pool B native rollouts from BU start states** (§3 Step C).

---

## 1. Verified Empirical Ground Truth & Post-Mortem of What Failed

### 1.1 Historical Progression (Fixed-Seed Gold Stake `seed=100000` Unless Noted)

| Run | Architecture / Objective | Steps (Best @) | Gold Stake WR *(Eval Size)* | Notes & Verified Diagnostics |
|---|---|---:|---:|---|
| `rl_rl_run1` | `d384×8` baseline PPO (`OBS=8282`) | `570M` | `18.00%` *(300g `200k`)* | `12.33%` on 1,500g Gold audit (`b_black 14%`, `b_plasma 16%`) |
| `rl_rl_run2` | Rust speedups + `reorder_mask` + `share_ctl` | `353M` | `27.33%` *(300g `200k`)* | Stopped before Phase 1 migration |
| `rl_rl_run3_p1` | Phase 1: `deck_stats` + `macro_ctx` + `hl_gauss` + `aux` (`OBS=8512`) | `585M` (`530.8M`) | `38.00%` *(300g `200k`)* | — |
| `rl_rl_run4_p2` | Phase 2: `tactical_preview.rs` + `TacticalEncoder` (`OBS=8640`) | `1.0B` | `48.67%` *(300g `200k`)* | `47.78%` on 450-ep audit, `14.6%` lethal pointer leak |
| `rl_phase3_pwin_v2` | Phase 3: pure `P(win)` (`reward_blind=0`, `AnchorPolicy`) | `82.2M` | `50.67%` *(300g `200k`)* | Stopped early |
| `phase4_exit_v2` | Gumbel 1-ply ExIt (`H=2`, 3 cycles, 1,536 games) | `3 cycles` | **`48.15%`** *(15k baseline)* | Search `60.16%`, greedy drifted `50.0% -> 47.33%`; `b_black 16.9%` |
| `rl_phase3_pwin_rustmask_v2` | Phase 2B `RustMaskGate` (`OBS=8928`) + pure `P(win)` PPO | `262.1M` | **`52.60%`** *(1,500g)* | `[50.07%..55.12%]`, `ante=6.78`, `b_black 26%`, `b_plasma 47%` |
| `rl_phase3_pwin_shop_v1` | Stage A+B (`OBS=9144`, `gae=0.995`, `ent 0.70->0.40`) | `484.9M` (`170.4M`) | **`53.60%`** *(1,500g)* | `ante=6.69`, `92.5` reorders/g, `1,525` `ACT_PLAY` misses |
| `rl_phase3_pwin_shop_v2` | Stage D0 cleanup (`toggle_cost`, `skip_explore=0.15`) | `157.3M` (`last`) | **`53.07%`** *(1,500g)* | Reorders `92.5 -> 9.15/g`, `ACT_PLAY` misses `1,525 -> 42` |
| `exit_d512_beam_v1` | Offline 500k beam replay (`d512×12` from scratch) | `5 cycles` | `15.83%` *(600g)* | Offline memorization (`brier=0.019` replay); **REJECTED** |
| `distill_d512_dagger_v1` | Online DAgger (`d384×8 shop_v2/last -> d512×12`) | `54.5M` (`45.9M`) | **`51.87%`** *(1,500g)* | Clean `d512` bootstrap with calibrated `HLGauss` + `aux` |
| `rl_d512_pwin_v1` | Pure `P(win)` PPO (`d512×12`, `43.0M` params) | `314.6M` (`163.8M`) | **`57.93%`** *(1,500g)* | `[55.42%..60.41%]`, `ante=6.96`, `b_black 16%`, `b_nebula 47%` |
| `rl_d512_pwin_v2` (`last`) | Pure `P(win)` PPO (`kl_min=0.25`, `4× b_black`) | `314.6M` (`314.6M`) | **`59.27%`** *(1,500g)* | `ante=7.03`, `b_black 20%`, `100%` grad-clipped at `0.5` |
| `rl_d512_e0b_v1` (`best`) | Phase E0b (split clip `2.0/1.0`, exact `behav_lp`, Tier-0 scan) | `19.7M` (`u=600`) | **`61.07%`** *(1,500g raw)* | `ante=7.13`, `b_black 28%`, `b_plasma 58%`, `kl_max=0.00117` |
| `rl_d512_e1_crn_v1` (`best`) | Phase E1 (`OBS=9343`, `hl_gauss_pwin`, `K=4` CRN, `131k`) | `132.6M` (`u=1004`) | **`59.93%`** *(1,500g raw)* | `share_ctl` starved `vf->0.04`; `ent_coef=0.01` blew `ent->0.46` |
| **`rl_d512_e1b_crn_v1` (`best`)** | **Phase E1b** (CRN + warmup/clip fixes) | `162.1M` (`u=2442`) | **`61.47%`** *(1.5k)* / **`58.72%`** *(5,000g raw)* | `b_black 21.0%` (5k), `mc_rmse=0.307`; plateaued on blind `T=64`/CRN PPO |
| **Phase E1.5 (`e1b/best` + solver)** | Modular zero-peeking Rust combat solver ([solver/](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/solver/mod.rs)) | Zero-shot | **`61.17%`** *(600g)* / **`62.67%`** *(150g)* | `DNA 100%`, `Sixth 58.3%`, `Trading 47.1%`, `BP->Burglar 100%`, `BP->Cartomancer 95%` |
| `rl_d512_e2a_crn_v1` (`best`) | Phase E2a (`--combat-solver --v-mc-blend 0.35`, `vf_min=0.25`) | `81.0M` | **`58.00%`** *(300g assisted)* | `shop_rmse=0.2717`, `shop_r2=0.4652`, `ENS(4) r2=0.4780` |
| **`rl_d512_e2a_crn_v2` (degraded)** | Phase E2a (`v_mc=0.50`, `vf_min=0.45`, `lr=1.5e-5`, `3.6k` upds) | `241.9M` (`u=3649`) | **`64.00%`** *(150g peak)* -> **`56.00%`** *(600g final)* | `win_fresh 54.9%->45.6%`, `ent 0.375->0.250`, `vl 1.80->2.22`, `act_jmove 1.2%->3.8%`, `shop 43.6%->40.4%`, `solv 1.5%->2.2%`, `mc_r2 ~0.50–0.56` |
| **Phase E3 300g Eval (`e2a_v1/best`)** | Depth-Symmetric `POST_BLIND` Gumbel-KL (`verify=0`) + All-Hand Combat MCTS | Zero-shot | **`61.67%`** vs `58.00%` Greedy *(300g)* | `+3.67%`, `ante 7.28`, `skip 0.8%`, `rerolls 25.0/g`, **`6.76s/g`**; almost all gain from combat MCTS (`+5.33%` 150g) |

**Loss Timing Baseline (`rl_d512_pwin_v2`, `611` losses in `1,500g`):** **Antes 1–3 = `39.9%`** (`A1:81, A2:94, A3:69`; `b_black` loses `47/80` here); **Antes 4–6 = `45.3%`** (`A4:80, A5:114, A6:83`; `b_plasma` collapses in A5–6 dying with `$18.65`); **Antes 7–8 = `14.7%`** (`A7:41, A8:49`). Nearly **`85.3%` of failures** stem from Antes 1–6 economy, scaling, skip, and pivot decisions.

---

### 1.2 Four Verified Code-Level Root Causes of `e2a_crn_v2` Degradation (Must Fix First)

Comparing `metrics.csv` and `config.json` across `e1`, `e1b`, `e2a_v1`, and `e2a_v2` isolates four concrete, interacting bugs in the current PPO/CRN trainer:

| Run (upd 100 -> final) | `lr` | `kl` | `vf_coef` | `grad_muon` (clip=2.0) | `grad_adam` (clip=1.0) | `ent` | `act_jmove` | `vl` | `win_fresh` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `e1_crn_v1` (`v_mc=0`, `vf_min=0.005`) | `3.7e-6` | `0.0011` | `0.052` | `1.82 -> 1.87` | `0.94 -> 0.85` | `0.46 -> 0.37` | `1.18% -> 1.68%` | `2.06 -> 2.01` | `52.0% -> 53.3%` |
| `e1b_crn_v1` (`v_mc=0`, `vf_min=0.25`) | `2.3e-6` | `0.0011` | `0.250` | `2.62 -> 2.70` | `1.20 -> 1.08` | `0.45 -> 0.36` | `1.10% -> 1.46%` | `2.06 -> 2.02` | `52.2% -> 52.2%` |
| `e2a_crn_v1` (`v_mc=0.35`, `vf_min=0.25`) | `2.5e-6` | `0.0012` | `0.250` | `2.54 -> 2.55` | `1.03 -> 0.98` | `0.42 -> 0.39` | `1.20% -> 1.17%` | `2.00 -> 1.96` | `52.4% -> 53.3%` |
| **`e2a_crn_v2`** (`v_mc=0.50`, `vf_min=0.45`) | **`1.49e-5 -> 7.69e-6`** | **`0.0097 -> 0.0031`** | **`0.450`** | **`3.53 -> 3.65` (`4.8`)** | **`1.36 -> 1.53` (`1.95`)** | **`0.36 -> 0.25`** | **`1.37% -> 3.79%`** | **`1.95 -> 2.22`** | **`50.5% -> 45.6%`** |

1. **Bug 1 — Dr. GRPO Uncentered Step-Sum Length-Farming (`act_jmove_share` `1.2% -> 3.8%`):** In [crn_collector.py#L950-L959](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/crn_collector.py#L950-L959), `adv_ep` mixes RLOO and `g_ret - ep.v`, while [ppo.py#L273-L274](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/ppo.py#L273-L274) (`use_dr_grpo=True`) skips mean-centering and averages per step (`pg_vec.sum() / n_act`). Meanwhile `crn_collector.py:942–947` discards Rust's `-toggle_cost` ([balatro/mod.rs#L1400-L1404](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/balatro/mod.rs#L1400-L1404)), and any non-identity swap whenever `order_may_matter=True` gets `ro_unneeded=0`. Every extra `REORDER_JOKERS` inside a winning trajectory therefore creates a **free positive-advantage step**, amplified by `shop_preview_lr_mult=15.0` ([optim.py#L91](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/models/optim.py#L91), [tactical.py#L166](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/models/tactical.py#L166)) blasting `shop_reorder_bias` at `15×` LR directly onto `REORDER_JOKERS` logits!
   - **Required Fix:** Set `shop_preview_lr_mult=1.0`, normalize advantages **per trajectory (`1 / L_i`) or per probed decision segment** (never raw step-sum), and mask/deduplicate redundant `REORDER_JOKERS` moves cleanly.
2. **Bug 2 — Episode-Length Skew (`L_win >> L_lose`) + `ent_coef` Floor Lock (`ent 0.375 -> 0.250`):** Winning runs average `~260–340` steps vs `~40–140` for losses (`~3×` positive step mass per `K=4` group), while dual-clip ([ppo.py#L464](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/ppo.py#L464)) caps negative steps at `-3 * a_` and `ent_target = 0.26 -> 0.18` pinned [schedules.py#L31-L33](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/schedules.py#L31-L33) at `ent_coef = 0.0001` for `3,350` consecutive updates.
   - **Required Fix:** Per-decision / per-trajectory normalization + balanced entropy target (`>= 0.28–0.32`) or KL anchoring.
3. **Bug 3 — Binary-MC Value Loss Hijacking the Shared Transformer Trunk (`vl 1.80 -> 2.22`, `fresh 54.9% -> 45.6%`):** Raising `v_mc_blend` to `0.50` while hard-flooring `share_vf_min=0.45` (`8.7×` above `e1`'s natural `0.052` equilibrium, overriding `share_ctl` at [schedules.py#L69](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/schedules.py#L69)), at `3.2×` LR (`1.5e-5`) and `kl_start=200`, flooded joint clipping ([ppo.py#L215](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/ppo.py#L215)) with pure Bernoulli outcome noise (`grad_norm_muon = 3.5–4.8` vs `2.0`), cutting effective `pg` steps by `~2×` and corrupting [BatchedMuon](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/models/speed.py#L226-L240) trunk features.
   - **Required Fix:** Keep `share_vf_min <= 0.05` (or decouple critic into its own detached backbone/optimizer) and NEVER feed raw single-draw `v_mc_blend=0.50` into the shared policy trunk.
4. **Bug 4 — `mask_solver_actor=True` Unsupervised Drift (`solver_override_share 1.49% -> 2.22%`):** Zeroing `pg` and `ent` on solver-rescued steps ([crn_collector.py#L754-L760](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/crn_collector.py#L754-L760), [ppo.py#L438](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/ppo.py#L438)) left actor logits unsupervised once `anchor_kl -> 0` at update 400, drifting high-stakes combat logits while turning tactical blunders into `R=1` wins.
   - **Required Fix:** Run `--no-mask-solver-actor` + explicit supervised distillation from solver/search decisions instead of `actor_mask=0`.
5. **Two Additional Hidden Code Bugs Discovered:**
   - **In-sample leak in `CrossFittedCriticEnsemble`:** [layers.py#L98](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/models/layers.py#L98) forks `h_mid` at `max(0, L - 2)` (**layer 10 of 12**), and [critic.py#L219-L233](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/models/critic.py#L219-L233) computes `head.forward_logits(ro_base + ro_delta)` where `ro_base` is the **layer-12 readout trained in-sample on all seeds**! Meanwhile [ppo.py#L478-L479](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/ppo.py#L478-L479) and [ex_it.py#L171-L172](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/ex_it.py#L171-L172) *sum* `vl + vl_f`, doubling critic trunk weight. **Fix:** Detach `ro_base` completely (or train an independent detached critic backbone on multi-rollout targets).
   - **Upward ANOVA bias in `crn_rho_seed`:** [crn_collector.py#L992-L993](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/crn_collector.py#L992-L993) omits the finite-$K$ correction `-(1-ρ)/K`, inflating true `ρ_seed ≈ 0.64` up to reported `~0.73–0.78`.

---

### 1.3 Critic Ceiling Math: Why Single-Draw `mc_r2 >= 0.65` Is Broken & `shop_rmse = 0.270` Hides `~9pp` Error

By the Law of Total Variance for binary run outcomes $R \sim \text{Bernoulli}(V^\pi(s))$:
$$\text{MSE}(\hat{V}, R) = \underbrace{\mathbb{E}[V^\pi(s)(1 - V^\pi(s))]}_{B^* \text{ (irreducible Bayes Brier)}} + \underbrace{\mathbb{E}[(\hat{V}(s) - V^\pi(s))^2]}_{\sigma^2_{\text{err}} \text{ (reducible critic error)}}$$

- **Why `mc_r2 >= 0.62–0.65` on single `{0,1}` draws is physically unattainable at 60% WR:** Even an omniscient oracle knowing the entire future RNG seed $\omega$ at $t=0$ achieves $R^2(t=0) = \rho_{\text{seed}} \approx 0.64$, while a causal Ante 1 critic only achieves $R^2(\text{Ante 1}) \approx 0.12\text{–}0.20$. Weighted across full Ante 1–8 episodes, the true Bayes ceiling is **`mc_r2* ~ 0.58–0.63` (`mc_rmse* ~ 0.295–0.315`)** — explaining why `e1b`, `e2a_v1`, and `e2a_v2` all plateaued around `mc_r2 ~ 0.50–0.56`.
- **Why `shop_rmse = 0.270` STILL masks catastrophic critic error for search:** On fixed 150g shop states, winning runs visit `~3×` more shops (`p_shop ≈ 0.83`, `Var(R_shop) ≈ 0.139`). There, the irreducible Bayes floor is **`B* ≈ 0.065` (`RMSE* ≈ 0.255`)**. Plugging in our measured **`shop_rmse = 0.270`** (`ENS(4) = 0.2685`, `e2a_v1 = 0.2717`, `e2a_v2 = 0.2691`):
  $$\sigma^2_{\text{err}} = 0.270^2 - 0.0650 = 0.0079 \implies \mathbf{\sigma_{\text{err}} \approx 0.089\text{ (8.9 percentage points!)}}$$
  That `8.9pp` error is **`2–5×` larger than real shop action deltas (`0.01–0.04`)**, and naive checkpoint averaging `ENS(4)` cut `σ²_err` by only `~24%` because all 4 checkpoints share the **same narrow on-policy 60% distribution bias**.
- **Actionable Fix:** Stop using single-draw `mc_r2` / `shop_rmse` as critic promotion gates. Benchmark critics against **multi-rollout CRN averages $\bar{R}_M(s)$** (`M = 16–32` rollouts across 200 diverse shop/branch states) using **$\text{RMSE}(\hat{V}, \bar{R}_M)$** (target **`<= 0.115`** overall / `<= 0.145` off-policy & BU, recognizing the `M=16` Binomial noise floor is `~0.106`) and **pairwise $\Delta\hat{V}$ action-ranking accuracy** (target **`>= 85%`** on $|\Delta \bar{R}_M| \ge 0.03$).

### 1.4 Step B, Step C VinePPO, & Step E Search Pivot Post-Mortem

Every post-Step-A run was logged cleanly and falsified rapidly; the empirical record resolves what failed and why:

1. **Baseline Asset Verification (`rl_d512_e2a_crn_v1/best.pt`, `~57.7%–60%` assisted / `~58%–61%` raw):**
   - `tools/bench_critic_mc.py` (`200` states × `M=16` CRN worlds, [critic_mc_bench.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/critic_mc_bench.json)): `RMSE=0.1328`, `R^2=0.7377`, `on_policy=0.1017`, `off_policy=0.1035` (virtually at the `~0.106` `M=16` Binomial floor), `bu_pool_b=0.1979`, **`pairwise ΔV acc = 88.6%` (`31/35`)**. The baseline critic already ranks on-policy and off-policy shop/skip branches accurately; only BU-like states (`bu_pool_b`) show calibration error.
   - `tools/audit_bu_disagreement.py` (`50` held-out BU VODs, `10,991` clean macro steps, [bu_disagreement_audit.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/bu_disagreement_audit.json)): `top1=40.5%`, `top3=74.8%`, `END_SHOP@$25+` `BU=11.0% vs RL=4.1%`, `Reroll` `BU=23.1% vs RL=11.8%`, `Skip` `BU=5.88% vs RL=0.86%` (`tag_investment`: `40.5% vs 7.1%`). Top confusions: `REROLL_SHOP -> SELL` (`449`), `REROLL_SHOP -> OPEN_PACK` (`332`), `OPEN_PACK -> SELL` (`323`), `END_SHOP -> SELL` (`302`).
2. **Step B (`bc_bu_macro_v1`, `--macro-only` on shared `d512` trunk) — `68.1%` offline / `0%` live WR:**
   - [bc_bu_macro_v1/metrics.csv](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/metrics/bc_bu_macro_v1/metrics.csv): `val_action_ce=0.893` at epoch 4 (`val_top1=68.1%`, `val_top3=93.2%`, `val_full_acc=64.1%`), then overfit (`0.958` at ep7).
   - **Fatal flaw:** Fine-tuning the shared 43M `d512` trunk exclusively on Shop/Pack/BlindSelect steps overwrote `SelectingHand` combat representations (`sim_greedy_win=0%`, `mean_ante=2.14–2.35`). Thus `bc_bu_macro_v1` **cannot** be used as a raw KL target or live warm-start without combat preservation.
3. **Step C (`vine_step_c_v1`, `v2`, `v2_overnight`, `v3`) — Stalled at `~60–62%` or Collapsed:**
   - `v1` (`20c`, `bu_kl=0.04->0`, `solver_distill_coef=0.20`): held `57.3%–60.3%`, dropped to `55.7%` after `bu_kl` hit `0`.
   - `v2` (`15c`, `bu_kl=0.12->0.02`, `bu_q_filter=True`, `32k` critic ring): `eval_raw 58.7%->61.0%`, `eval_ass 56.0%–59.7%`, `bu_macro_kl` stuck at `3.46–3.49`; `bench_critic_mc` on `last.pt`: `RMSE=0.1351`, `R^2=0.7693`, `off_policy=0.1399`, `bu_pool_b=0.1800`, `pairwise_acc=76.7%` (`23/30`).
   - `v2_overnight` (`154c`, `--no-bu-q-filter`, `lr=4e-5`): collapsed `59.7% -> 35%–40%` (toxic KL to `0%`-WR `bc_bu_macro_v1` + unweighted `pg_terms` logit-leakage bug + combat drift).
   - `v3` (`12c`, weighted-centered PG, `bu_kl=0.0`, `anchor_kl_coef=0.02`, `horizon_antes=3`, `ent_coef=0.004`, [vine_step_c_v3/metrics.csv](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/metrics/vine_step_c_v3/metrics.csv)): `c3=62.33%` ass / `58.67%` raw, `c6=59.33%`, `c9=61.67%`, `c12=60.33%`; **`pg_loss` averaged only `-0.0005` to `-0.0011` (`+0.00062` at c7)** and was **drowned `4×–8×` by `ent_coef=0.004` (`-0.002..-0.004`)** pushing logits toward uniform while `anch_kl` drifted `0.0095 -> 0.0487` (`16` gradient steps/cycle over `1024` states with `+3`-Ante compressed Q contrasts cannot overcome `ent_coef=0.004`).
4. **Step E Search Pivot Diagnostic (`step_c_pivot_300` on `rl_d512_e2a_crn_v1/best.pt`, `n=300`):**
   - Greedy (`--combat-solver`): **`57.67%`** (`mean_ante=6.99`, `57s`).
   - `--macro-vine-search` (`max_ante=5, arms=4, worlds=8, horizon_antes=3, ent_thresh=0.35`): **`41.00%` (`-16.67%`)**, `mean_ante=6.08`, **`shop=7,003`** (`23.3/game`), **`overrides=2,836`** (`40.5%` rate = `9.5/game`), **`50.11s/game`** (`3h 48m`).
   - **Root cause:** With `W=8` worlds and downstream shop RNG divergence (`ρ ≈ 0.5`), $\text{SE}(\Delta \hat{Q}_8) \approx 0.14$. Setting `req_margin=0.012` triggered `9.5` coin-flip overrides per game (each compounding Winner's Curse), while synchronous `macro_gi` batches drained down to `1` slot (`~3k sps`).

---

## 2. Honest E3 Benchmark Audit & Hard Go/No-Go Gate

| Benchmark Run (`seed=100000`, Gold S8) | Greedy WR | Search WR | Delta | Speed | Behavioral Diagnostics |
|---|---:|---:|---:|---:|---|
| **E3 300g Paired Gate** (`e2a_v1/best`, `verify=0`) | `58.00%` | **`61.67%`** | **`+3.67%`** | **`6.76s/g`** (`2,029s`) | `ante 7.28 vs 6.99`, `blinds 20.75 vs 19.91`, `skip 0.8%` (`33/4203`), `rerolls 25.0/g`, `overrides_round 977`, `leth_fix 66`, `gen_play_miss 0` |
| **Round-Only All-Hand MCTS** (`150g`, `--search-batched`) | `58.67%` | **`64.00%`** | **`+5.33%`** | `4.68s/g` | `ante 7.32 vs 7.07`, `skip 0.6%` — proves tactical combat search drives the gain |
| **Shop-Beam `verify=0` + `h<=2.5` Gate** (`150g`) | `58.67%` | `59.33%` | **`+0.66%`** | `2.65s/g` | Near-zero macro gain from 1-blind `POST_BLIND` beam alone |
| **Stage-2 `verify=2` (`critic_folds=0`)** (`60g`) | `61.67%` | `58.33%` | **`-3.33%`** | `5.02–13.2s/g` | Overfitted `V_hat` (`+0.015` threshold Goodharting; `SE ≈ ±6.3%` at `n=60`) |

### Hard Go/No-Go Scorecard

| Gate Criterion | Requirement | E3 Observed Result | Verdict |
|---|---|---|---|
| **Macro Search Edge** | `>= +3.5%–4.0%` driven by Shop/Pack/Skip decisions | **FAIL:** `+0.66%` (shop-beam only) / `-3.33%` (`verify=2`); `+3.67%` is combat-driven | **NO-GO** |
| **Self-Play Throughput** | `<= 2.0–3.0s/game` for rapid ExIt cycles | **FAIL:** `6.76s/g` (`>2×` over budget) | **NO-GO** |
| **1-Blind Horizon Soundness** | Non-exploitable shop/skip evaluation | **FAIL:** Small/Big Blind clears `p ~ 0.95+`; delegates long-horizon scaling `100%` to `σ_err ≈ 0.089` critic (`ro_base` leaks in-sample even with `critic_folds=4`) | **NO-GO** |
| **ExIt Loop Integrity** | Unbiased full-run RL / distill updates | **FAIL:** [ex_it.py#L551-L692](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/ex_it.py#L551-L692) (`_interleaved_ppo_tune`) still instantiates truncated `T=64` `RolloutCollector` (`ppo_num_steps=64`) | **NO-GO** |

**Strategic Decision:** **Do NOT launch a 12–24h 1-blind E3 `ex_it.py` run.** Distilling E3 as-is would only bake in combat MCTS and minor next-blind fixes before stalling in the **`64%–68%` greedy (`68%–71%` search)** band. Instead, **retain all E3 engineering wins** (unified CRN `_world_seed`, aligned `_BOSS_DELAYED_TAG_IDS`, safe `lethal_verb_guard`, unforced solver/copier MCTS candidate arms, Rust `probe_children`) and **pivot directly to Steps A -> B -> C**.

---

## 3. Revamped Roadmap from ~61% -> 90%+ Gold Stake Winrate

### Step A — Zero-Training BU Disagreement Audit (`OBS=9343`) + 4 RL Bugfixes + Critic Benchmark

We possess **`496` scraped Balatro University runs** in `output/prod/trajectories/` (**`495` Gold Stake / `1` Blue Stake, `490/496` reach Ante `>= 8` [`98.8%`], `65` Black Deck runs, `172,064` compiled steps** in `training/behavior_clone/cache/`) that have never been re-encoded to `OBS=9343` or compared against our `d512` RL policy.

#### 1. Fix 5 Verified Schema & CV-Hydration Bugs Before Audits
1. **Remove 3 hardcoded `8326` literals:** Replace `8326` in [dataset.py#L144](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/behavior_clone/dataset.py#L144), [L329](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/behavior_clone/dataset.py#L329), and [L388](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/behavior_clone/dataset.py#L388) with dynamic `obs_layout()[1] + len(SEL_FEATURES)` (`9387`).
2. **Prevent stale cache loads:** Bump `CACHE_SCHEMA_VERSION = 8` ([dataset.py#L34](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/behavior_clone/dataset.py#L34)) and include `obs_size` and `reorder_mask` in `_dataset_fingerprint`.
3. **Fix `reorder_mask=False` action-mask mismatch:** Pass `reorder_mask=True` to `_WORKER_ENV = BalatroEnv(...)` ([dataset.py#L135](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/behavior_clone/dataset.py#L135)); `reorder_mask=False` causes a **`54.4%` (`615/1,130` steps) mask mismatch** vs RL/E3.
4. **Fix 100% fabricated `bosses_seen`:** [dump/read.rs#L340-L344](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/dump/read.rs#L340-L344) reads `bosses_used`, which [state_bridge.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/sim/state_bridge.py#L830-L1237) never sets—leaving `bosses_seen` identically `{bl_club}` on 100% of steps. Accumulate seen bosses per run in Pass 1 and write `dump["bosses_used"]`.
5. **Fix Shop CV Hydration Holes & Restrict Scope to Clean Macro Steps:** `need_post_shop_fallback` ([state_bridge.py#L541-L552](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/sim/state_bridge.py#L541-L552)) misses `USE_CONSUMABLE` (`45.5%` empty `shop_cards`), `REDEEM_VOUCHER` (`9.0%`), `END_SHOP` (`8.9%`), `SELL_CARD` (`6.6%`), and `REROLL_SHOP` (`6.3%`), zeroing shop previews/econ items. Extend fallback hydration to those actions and drop unrecoverable empty-shelf CV artifacts. **Restrict BU disagreement/training strictly to clean `Shop` / `Pack` / `BlindSelect` steps**, avoiding `dump/read.rs:203–206` zeroing `last_hand_*` (`round_ctx[0..4] = [0,0,0,-ln(blind)]` on `39.9%` of steps) and `PLAY_GENERIC` High Card aliasing.

#### 2. Step A Deliverables (Zero Training Cost, ~`0.5–1` Day Eng + Minutes Runtime)
- **Disagreement Audit (`tools/audit_bu_disagreement.py` on the 50 held-out BU validation runs, `8,802` Shop/Pack/BS steps):** Log `D_KL`, top-1 match, and state-by-state ranked divergences across `Shop` (`BUY` vs `REROLL` vs `END_SHOP` vs `SELL`, `$25+` interest exits, voucher/consumable timing), `Pack` picks, `BlindSelect` (`4.05%` BU skips vs `0.8%` RL), **Black Deck Ante 1–2 decisions** (`65` BU Black runs), and critic `V(s)` over/under-confidence.
- **200-State Multi-Rollout Critic Benchmark (`tools/bench_critic_mc.py`):** Sample 200 Ante 1–6 Shop/Skip states (100 on-policy + 50 off-policy counterfactual buys/skips + 50 verified legal BU Pool B states), run `M=16–32` paired CRN full rollouts per state, and establish baseline `RMSE(V_hat, R_bar_M)` and pairwise `ΔV` ranking accuracy.
- **Patch the 4 RL/Critic Bugs (§1.2):** `shop_preview_lr_mult=1.0`, per-trajectory/segment advantage normalization, `share_vf_min=0.05` (and detached `ro_base` / decoupled critic), `--no-mask-solver-actor`, and unbiased `crn_rho_seed`.
- **Pivot Check:** Only change focus away from macro Shop/Pack/BlindSelect if BU vs RL macro agreement on clean Shop/Skip states is already `> 85%` (implausible given `25.0` rerolls/g and `46%` `$25+` exits).

---

### Step B — Actor-Only BU Macro Teacher (`π_BU`) & On-Policy KL Anchor

#### Why Step B MUST Come Before Full-Run Rollout Search (The `p^m` Coupling Trap)
Verified metrics on `e1b` (`58.7%` WR, [diag_d512_e1b_best.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/diag_d512_pwin_v2.json)) show that under our current `~60%` policy `π_60%`:
- **`$25+` interest shop exits:** only **`45.7%`** (`24.2` rerolls/g, `19.3` sells/g).
- **`Vagabond` (`<= $4` discipline):** fails `50%` of shops / `51%` of plays.
- **`Obelisk`:** `100%` reset rate; `DNA` / `Trading Card` / `Sixth Sense` without solver: `0%`.

For any coupled strategy requiring $m$ consecutive disciplined shops/rounds, rollout retention scales as $p^m$: holding `$25+` across `m=4` shops under `π_60%` occurs only **`0.457^4 = 4.4%`** of the time, and `Vagabond` over `m=6` rounds occurs **`1.6%`**. Thus naive full-run rollouts under `π_60%` immediately waste `$25` on the very next shop and **systematically undervalue `$25+` interest, `Vagabond`, `Obelisk`, and multi-ante `Baron + Mime` pivots!**

#### Anti-Memorization & Critic-Contamination Rules (Non-Negotiable)
1. **NEVER train `v_dist`, `aux`, or `critic_folds` on BU runs:** BU cache `value_target` currently stores suffix blind wins (`0..46.6`, NOT `P(win)`), **`490/496 = 98.8%` reach Ante 8** (zero failure contrast), and CV-reconstructed features leak `V -> 0.99` shortcuts on BU-like states! Mask critic/aux loss strictly to `0` on all BU data.
2. **NEVER mix constant `5%–15%` BU CE into long RL runs:** There are only **`75,381` Shop/Pack/BS steps** across `445` train runs (`571` params/sample for `43M` `d512` — `5×` higher than `run95`, which peaked at **Epoch 4** in `bc_run{1,3}` and reached `99.7%` train / `+80%` val-loss explosion by Epoch 20!). Mixing `5%–15%` BU steps into `250–1,000` `131k`-step RL updates hits **`21.7–260.8` epochs** = catastrophic memorization of the 445 VODs and their deck skew (`Ghost/Black/Painted/Zodiac = 48.8%` vs `Green 2.4%`).
3. **Recommended Design — Frozen Early-Stopped BU Macro Teacher `π_BU` + On-Policy KL Anchor:**
   - Train an **actor-only** `d512` BU Macro-BC teacher `π_BU` strictly on the clean `~75k` Shop/Pack/BlindSelect steps with `muon_wd=0.10`, `label_smoothing=0.05`, **inverse-frequency deck reweighting**, and **exact shop/booster/pack slot-permutation augmentation** (`4! = 24×` shop slots, `2!` boosters, `5!` packs — permuting tensors + `BUY_i`/`OPEN_i`/`PICK_i` targets identically). **Early-stop strictly at min held-out 50-VOD `val_macro_ce`** (Epoch 3–4).
   - Regularize fresh simulator rollouts during RL / Step C with **on-policy macro KL anchoring** `β(t) · D_KL(π_BU(·|s) || π_θ(·|s))` (macro states only, `β: 0.04 -> 0.0`, optionally **Q-filtered** where `Q_hat(s, a_BU) > Q_hat(s, a_θ)`). Querying frozen `π_BU` on *fresh on-policy states* makes VOD memorization impossible while lifting future-shop discipline (`$25+` exits `46% -> 65%+`, flipping `p^4` from `4.4% -> 18%–32%+`) BEFORE full-run search launches! *(If direct replay mixing is ever used inside short `1M–2M` sample ExIt distill cycles, cap exposure at **`<= 3.0` effective epochs** with an automatic `+0.02` val-CE kill switch.)*

---

### Step C — Selective Full-Run CRN Rollout VinePPO + Off-Policy Decoupled Critic

#### 1. Measured RTX 5090 Compute Budget & Horizon Tradeoff
Live uncontended RTX 5090 + 16-thread benchmarks (`task-5049`, `OBS=9343`): **`nn_only` hits `2,285 sps` (`B=256`), `5,605 sps` (`B=512`), `8,718 sps` (`B=1024`)**; `clone_env` takes `14.9 µs` and `load_slots(1024)` takes `8.09 ms` (`<0.04%` of a rollout batch). With ~`300` steps/game and `M_dec` macro branch points in Antes 1–6 (mean branch Ante `~3.2` ⇒ **`L_rem ≈ 200` steps** full-run, `120` for `+3` Antes, `80` for `+2` Antes; Rust Surgical Guard firing only on `~1.5%` steps yields `~6.0–7.5k sps`, vs `8.7k sps` `nn_only`):

| Horizon | Config (`M_dec, A, K`) | Branch Steps/g | Sec/g (`@8.7k` / `@6.5k sps`) | Games/hr (`@8.7k`) | 256g Cycle | Speed vs E3 (`6.76s/g`) |
|---|---|---:|---:|---:|---:|---|
| **Full-run (`L_rem=200`)** | `M=6, A=4, K=8` | `38,400` | **4.44s** / 5.94s | `811` | `18.9 min` | **0.66× (Faster!)** |
| **Full-run (`L_rem=200`)** | **`M=8, A=4, K=8`** | `51,200` | **5.91s** / 7.91s | `609` | `25.2 min` | **0.87× (Faster than E3!)** |
| **Full-run (`L_rem=200`)** | `M=8, A=4, K=16` | `102,400` | **11.78s** / 15.79s | `306` | `50.3 min` | `1.74×` |
| **Full-run (`L_rem=200`)** | `M=8, A=4, K=32` | `204,800` | **23.53s** / 31.54s | `153` | `100.4 min` | `3.48×` |
| **`+3` Antes (`L_rem=120`)** | `M=8, A=4, K=8` *(post-calib)* | `30,720` | **3.56s** / 4.77s | `1,012` | `15.2 min` | **0.53×** |
| **`+2` Antes (`L_rem=80`)** | `M=8, A=4, K=16` *(post-calib)* | `40,960` | **4.73s** / 6.33s | `761` | `20.2 min` | **0.70×** |

#### 2. Paired-CRN Power Math — Why VinePPO (`K=4–8`) Strictly Beats `argmax` ExIt (`K=16–32`)
Exact paired-CRN standard error across $K$ shared seeds at $p=0.60$ (`p(1-p)=0.24`), noting that cross-arm divergence (`BUY` vs `REROLL` shifting shop streams) lowers cross-arm correlation to **`ρ ≈ 0.40–0.60`** (below identical-policy `ρ_seed ≈ 0.64`):
$$\text{SE}(\Delta\hat{Q}) = \sqrt{\frac{2\,p(1-p)(1-\rho)}{K}}$$

| Cross-Arm `ρ` | `K` | `SE(ΔQ_hat)` | `A=4` (`+5pp` best arm): `P(best)` / Regret / **Winner's Curse Bias** | `A=4` (`+10pp` best arm): `P(best)` / Regret / **WC Bias** |
|---:|---:|---:|---|---|
| **0.50** | 8 | **17.32pp** | `35.7%` / `3.21pp` / **`+11.64pp`** | `48.0%` / `5.20pp` / **`+10.54pp`** |
| **0.50** | 16 | **12.25pp** | `41.7%` / `2.92pp` / **`+8.22pp`** | `59.5%` / `4.05pp` / **`+6.86pp`** |
| **0.50** | 32 | **8.66pp** | `48.9%` / `2.55pp` / **`+5.60pp`** | `73.9%` / `2.61pp` / **`+3.72pp`** |
| **0.75** | 16 | **8.66pp** | `48.1%` / `2.59pp` / **`+5.41pp`** | `70.8%` / `2.92pp` / **`+3.88pp`** |

- **`argmax` ExIt FAILS at `K=8–16`:** With `A=4` arms and a `+5pp` edge, `argmax` picks the best arm only `36%–48%` of the time and injects **`+5.4 to +11.6pp` Winner's Curse inflation**, distilling coin-flip noise unless you pay `23.5s/g` (`K=32`).
- **VinePPO (`K=4–8`) Has ZERO Winner's Curse:** Updating the actor linearly via counterfactual advantage $\hat{A}(s, a_i) = \hat{Q}_K(s, a_i) - \bar{Q}_K(s)$ **per probed decision state** (never raw episode step-sum!) is strictly unbiased. For a fixed rollout budget $C = N_{\text{states}} \cdot A \cdot K$, batch noise scales as $A(1-\rho)/C$ (independent of $K$!), so **`K=4–8` over `4×` more distinct states** dominates `K=32` `argmax` ExIt.
- **Full-Run Strictly Beats `+2/+3` Ante Truncation Now:** Until our critic is off-policy calibrated (`RMSE <= 0.050` vs $\bar{R}_{16}$), `+2` Ante truncation still leaves Ante 1–3 buys ending at Ante 3–5 where the current `σ_err ≈ 0.089` critic fails worst. **Full-run to terminal `R_T ∈ {0, 1}` costs `5.91s/g` (faster than E3!) with ZERO critic bias.** Only switch to `+3` Ante cutoff (`3.56s/g`) after the critic passes the Step C multi-rollout benchmark.

#### 3. Required Async Branch Architecture & Off-Policy Decoupled Critic
- **Avoid `search.py`'s `3.5–5.5×` Sync Drain:** Synchronous per-step branching ([search.py#L832-L1147](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/search.py#L832-L1147)) drops slot utilization from `256 -> 64 -> 1` due to `9:1` episode-length skew (`40` vs `360` steps) plus pageable H2D copies, slashing throughput from `8.7k sps` to `~1.5–2.5k sps`. Instead:
  1. Add a 15-line `snapshot_slot(i) -> PyBalatroEnv` to `PyBalatroVecEnv` ([balatro.rs](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/py/src/balatro.rs)).
  2. Build a decoupled **Async FIFO Branch Pool** feeding one persistent pinned-memory `BalatroVecEnv(B=1024)` at **100% slot utilization** (`~6.5–8.7k sps`). Discard intermediate branch rollout observations (keep only root obs + candidate actions + terminal `R_T ∈ {0,1}` ⇒ **`<100 MB` RAM**).
  3. Trigger probes ONLY on `M_dec = 6–8` high-uncertainty/high-leverage Ante 1–6 macro steps (`Shop`/`Pack`/`BlindSelect` where entropy or top1-top2 margin crosses threshold), always keeping `END_SHOP`, `SKIP_BLIND`/`SELECT_BLIND`, and composite `SELL -> BUY` moves in the candidate set, with the Rust Surgical Guard (`--combat-solver`) running inside rollouts so tactical jokers (`DNA`/`Sixth`/`Trading`/`BP`) are priced accurately.
- **Off-Policy Decoupled Cross-Fitted Critic (Trained Free Alongside Step C):**
  - **Detach `ro_base` completely** (or use a separate lightweight critic network with its own optimizer so value noise NEVER perturbs the actor trunk).
  - Train on the high-diversity mixture of **`Q_K(s, a_i)` branch targets from VinePPO** + **unbiased Pool B native rollouts launched from verified legal Ante 1–4 BU start states** (gives full covariate coverage of winning BU builds under *native* Rust RNG & current policy `π_θ`, zero target shift!).
  - **Gate to Unlock Multi-Ante Truncation / Test-Time Search:** 200-state Multi-Rollout `RMSE(V_hat, R_bar_16) <= 0.115` (`bu_pool_b <= 0.145`; note `M=16` Binomial noise floor alone is `~0.106`) and pairwise `ΔV` accuracy `>= 85%`. *(Already cleared on `rl_d512_e2a_crn_v1/best.pt`: `RMSE=0.1328`, `on_policy=0.1017`, `off_policy=0.1035`, pairwise `ΔV=88.6%`; `bu_pool_b=0.1979`.)*

---

### Step D — Hard-Deck Active Mining (`b_black` / `b_nebula` / `b_plasma`) + Solver Distillation & De-Scaffolding

1. **Dedicated Black Deck / Hard-Deck VinePPO Upsampling:** `b_black` gets `6×` fewer steps per run in standard PPO because losses die in `~40` steps. Explicitly allocate `25%–35%` of Step C's VinePPO branch probes to Antes 1–3 of `b_black`, `b_nebula`, and `b_plasma` (seeded from both BU's `65` Gold Black Deck runs and failure checkpoints).
2. **Close the Solver-to-Raw Gap (`--no-mask-solver-actor`):** Directly distill Rust Combat Solver moves (`pi_solver`, card-pick pointer, `RustMaskGate` thresholds, utility copier swaps, Hand-1 `DNA`/`Sixth`, Discard-1 `Trading`, and Ante 1–2 discards) into the actor via cross-entropy alongside VinePPO so unassisted raw play matches/beats solver-assisted (`unassisted_greedy >= assisted_greedy - 0.5%`). Retire hard overrides cleanly once unassisted parity holds (see §5).
3. **Architecture Relief Valve (Only If Representation-Bound at `~78%–80%`):** Currently, [policy.py#L390-L423](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/models/policy.py#L390-L423) sums `700+` global floats (`scalars`, `hand_levels`, `round_ctx`, `deck_stats`, `macro_ctx`, `bosses_seen`, `tactical`, `shop_preview`, `shop_econ`) into a single `d=512` `glob` token. Split `glob` into `4` specialized tokens (`glob_econ`, `glob_deck`, `glob_boss_vouch`, `glob_tactical`) if greedy progress plateaus near `78%–80%`.

---

### Step E — Test-Time Macro Search & Honest Scaling Toward 90%+

Be completely honest about **greedy vs test-time search ceilings** (expert humans spend 30–60 minutes per Gold Stake run planning combinatorial pivots):
- **Pure Unassisted Greedy `d512×12`:** Realistic ceiling **`78%–84%` Gold Stake** (`58%–70%` Black Deck).
- **`d512×12` + Fast Rust Combat Solver (`<5ms/step`):** Realistic ceiling **`82%–87%` Gold Stake** (`68%–78%` Black Deck).
- **`d512×12` + Rust Combat Solver + Test-Time Macro Search** (running `+2/+3` Ante or selective full-run CRN probes on pivotal Ante 1–5 shops/skips with the calibrated `RMSE <= 0.045` off-policy critic + risk-gated Combat MCTS): Realistic ceiling **`87%–92%+` Gold Stake (`75%–85%+` Black Deck)**.
- **Scale Beyond `d512×12` (`d768` / multi-`glob` tokens) ONLY IF:** Search reaches `>= 88%` while distilled greedy `d512` stalls `< 83%` with high distillation `KL > 0.08`.

---

## 4. Master Execution Roadmap, Wall-Clock Estimates & Kill/Pivot Gates

> [!IMPORTANT]
> **Mandatory Evaluation Gate Rule (Anti-Shortcut):** Never promote or declare breakthroughs off `60g` (`SE = ±6.3%`), `150g`, or `600g` spikes! Screen ideas on **`>= 300g`** (`SE = ±2.8%`) and require **`3,000g–5,000g` fixed-seed Gold Stake evals** (`seed=100000`, `±1.37%` CI at `5,000g`) + `last.pt` stability check + **unassisted (`--combat-solver` OFF) parity check** + 600g failure diagnostic before phase promotion.
>
> **Compute Anchor (`RTX 5090 + Ryzen 7 9800X3D`):** Baseline `--combat-solver` (`B=1024`, `fast_guard=False`) ran **`3,468 sps`** (`solv = 244.3 ms/step` = 84% of wall-clock due to Ante `<= 2` CRN-24 `solve_regime_b` discard simulation, plus redundant `HandMasker`/`pick_cards` calls on non-pointer rows). After implementing **`fast_guard=True`** in Rust (`70×` faster solver: `244.3 -> 3.5 ms` at `B=1024`), active-row `pick_cards` slicing, and `multiprocessing("spawn")` dataset compilation:
> - **Pure Transformer `m(xb)` microbenchmark (`compile=1` vs `0`):** `B=2048` eval = **`127,290 sps`** (`16.09 ms`), train = **`41,398 sps`** (`49.47 ms`).
> - **Eager `BalatroVecEnv + d512 + fast_guard=True` rollouts:** `B=1024` = **`14,166 sps`** (`solv=3.5ms`), `B=2048` = **`24,008 sps`** (`h2d=6.2ms, nn=53.2ms, solv=4.3ms, env=21.5ms` — **`6.9×`** speedup).
> - **End-to-End `vine_ppo` Persistent Branch Pool (`fast_guard=True`, measured):** `B=1024` = **`15,077 sps`** (`h2d=9.1ms, nn=41.6ms, solv=4.2ms, step=13.0ms`), `B=2048` = **`21,192 sps`** (`h2d=12.7ms, nn=54.3ms, solv=5.7ms, step=24.0ms`, **`6.1×`** faster than baseline, cutting `M=8, A=4, K=8` 51k-step full-run probe latency to **`~2.4s/game`**).
> *(Note: Always pass `--branch-envs 2048` and `--no-compile` on RTX 5090; dynamic `n_need` card-pick batching makes eager PyTorch bf16 faster than `torch.compile` guard overhead.)*

| Step | Core Deliverables | Eng Time | RTX 5090 Compute Time | Realistic WR Target (`3k–5k` Gold / Black) | Hard Pass Gates & Explicit Kill/Pivot Criteria |
|---|---|---:|---:|---:|---|
| **Step A: BU Audit + Bugfixes + Critic Bench** | Fix 5 `dataset.py`/`state_bridge.py` bugs -> recompile 496 BU runs (`OBS=9343`, `reorder_mask=True`, `spawn` pool); run 50-VOD BU Disagreement Audit; build 200-state `M=16` Critic Benchmark; patch RL/critic bugs. | `Done` | **`~3–5 min`** *(zero training)* | Diagnostic baseline (`~61%` / `~25%`) | **Pass:** Clean `0`-error Shop/Pack/BS BU re-encode + quantified top-KL macro divergence list + baseline `RMSE(V_hat, R_bar_16)`. **Pivot if:** BU vs RL macro Shop/Skip agreement already `> 85%` (would mean combat, not macro, dominates gap). |
| **Step B: Actor-Only BU Macro Teacher & KL Prior** | Train regularized actor-only `π_BU` on clean Shop/Pack/BS steps (`muon_wd=0.10`, `ls=0.05`, `--deck-reweight`, `--slot-perm-aug`, `--early-stop-patience 3`); warm-start/KL-tether `e2a_v1` policy on fresh simulator macro states inside Step C (`--bu-kl-coef 0.04 -> 0`). | `Done` | **`~10–25 min`** *(BC + optional short KL run)* | **`66%–72%`** assisted (`38%–50%` Black) | **Pass:** `$25+` shop exits `>= 62%`, rerolls `<= 15/g`, skips `>= 2%`, `300g`/`1,500g` assisted `>= 65%` with zero Ante 1–2 regression. **Kill/Adjust if:** `300g` assisted `< 61%` or Ante 1–2 loss rate rises `> +3%` (tighten KL tether). |
| **Step C: Selective CRN VinePPO + Combat/RL Anchor + Critic Calib** | `snapshot_slot` + Async FIFO Branch Pool (`--branch-envs 2048`, **`21.2k sps`**); proposal-weighted centered VinePPO (`sum w_i A_i = 0`, `--bu-kl-coef 0.0` using BU strictly as arm proposer, `--anchor-weights` + `--anchor-kl-coef 0.02`, `--horizon-antes 3`, `--probes-per-cycle 1024`, `--k-worlds 8`, `--critic-lr 5e-5 --critic-epochs 2`). | `Done` | **`~1–1.5 days`** *(~1–1.5h per 15-cycle batch)* | **`70%–78%`** assisted (`50%–65%` Black); **`66%–74%`** raw | **Pass:** `step_c_v3` `15c` reaches `>= 63%–65%` assisted; `1,500g–3,000g` >= `74%` assisted, `bench_critic_mc` **`RMSE(V_hat, R_bar_16) <= 0.115` (`bu_pool_b <= 0.145`)**, pairwise `ΔV` acc `>= 85%`. **Pivot if:** `step_c_v3` plateaus `< 63%` -> test 300g Step E `--macro-vine-search` and switch to Vine-ExIt if search edge `>= +4%`. |
| **Step D: Hard-Deck Mining + Solver De-Scaffolding** | Continue `vine_ppo` with `--hard-deck-branch-weight 3.0`, `--solver-distill-coef 0.25` (rolling `4096` replay), `--horizon-antes 3`; retire solver bypass once unassisted raw matches assisted. | `Done` | **`~1.5–3 days`** | **`80%–86%`** assisted (`68%–78%` Black); **`78%–84%`** raw | **Pass:** `5,000g` **purely unassisted (`--combat-solver` OFF)** `>= 78%–82%`, `unassisted >= assisted - 0.5%`, `b_black >= 68%`. **Kill/Pivot if:** Raw lags assisted `> 3%` after 3 distill cycles (inspect `RustMaskGate` / pick loss) or Black Deck stalls `< 65%`. |
| **Step E: Test-Time Macro Search & Scaling to 90%+** | Pivotal Ante 1–5 Shop/Skip CRN + `+3` Ante search (`eval.py --macro-vine-search`) using calibrated `RMSE <= 0.045` critic + `--combat-solver`; optional `d768` / `multi_glob_tokens` scale-up only if greedy caps `< 83%` while search `>= 88%`. | `Done` | **`~2–3 days`** *(search eval / ExIt + optional scale-up)* | **`87%–92%+`** search+solver (`75%–85%+` Black) | **Pass:** `3,000g–5,000g` Gold Stake **`>= 88%–90%+`**, `b_black >= 75%–80%+`. **Kill/Scale if:** `d512` distill `KL > 0.08` with search `>= 88%` and greedy `< 83%` -> scale architecture (`d768` / `--multi-glob-tokens`). |

### 4.1 Strategic Reset: Kill / Keep Decisions & Staged Execution Plan

#### Explicit Kill Decisions (Stop Sinking Compute Here Immediately)
1. **KILL `--macro-only` BC on Shared Trunk Without Combat Replay:** Overwriting the shared `d512` transformer on macro-only data guarantees combat amnesia (`68.1%` val top1 -> **`0%` live WR**). Never again optimize macro CE without mixed self-play/anchor combat supervision.
2. **KILL `W=8`, `req_margin=0.012` Macro Search (`--macro-vine-search` as currently configured):** Evaluating `23.3` states/game at `W=8` (`SE ≈ 0.14`) and overriding greedy on `+0.012` margin caused `-16.67%` collapse and `50s/game`. Never run multi-hour search or ExIt sweeps until a `<30 min` `300g` search screen cleanly beats Greedy by **`>= +3.0%`**.
3. **KILL Current `vine_ppo` Settings (`ent_coef=0.004` / toxic `bu_kl` / compressed `horizon_antes=3` small `W`):** With `|pg_loss| ~ 0.0006` and `|ent_loss| ~ 0.003`, SNR `< 0.25` — entropy pushes toward random while critic/anchor drift erodes combat. Only revisit VinePPO with fixed SNR (`ent_coef <= 0.0003`, `anchor_kl_coef >= 0.08`, `horizon_antes=0` or `K=12–16`) *after* Option A establishes a clean macro gain.
4. **KILL Premature Brute-Force Parameter Scaling (`d768` Alone):** Simply widening `d512 -> d768` without fixing the actual `OBS=9343` / `policy.py` / `vine_ppo.py` blind spots wastes compute. Revisit `d768` only in Tier 3 if `d512` saturates `< 85%` *after* fixing the structural bugs below.

#### Staged Path Forward (Fast `<30 min` Falsification Before Multi-Hour Runs)

| Stage | Option / Approach & Concrete Mechanism | Max Compute / Fast Screen | Exact Pass Gate (Else Pivot / Kill) |
|---|---|---|---|
| **Stage 1 *(FALSIFIED / CLOSED)*** | **Option A — Combat-Preserving BU Macro Injection (`bc_bu_hybrid_v1`, `bc_bu_hybrid_v2`):** Proved combat preservation works (`cmbt_top1 = 98.4%`), but pure BU macro imitation (`v2`, `0%` RL macro replay) collapsed to **`18.93%`** (`1,500g`, dying in A2–A4 holding `$20–$32`), and `78/22` hybrid (`v1`) hit **`57.68%`** (`5,000g`, `[56.31%..59.04%]`, `b_black 22.5%`) — below RL baseline. *Saved asset:* `bc_bu_hybrid_v1/best.pt` (`91.6%` BU top-3 macro recall) repurposed as Stage 3 `--proposer-weights`. | Completed (`~25 min` total) | **Closed cleanly:** Standalone BU macro BC cannot beat `59%` RL due to DAgger covariate shift; advance to **Stage 3 (`Option B`)**. |
| **Stage 2b *(DIAGNOSED & HALTED @ 59.42%)*** | **`vine_stage2b_h0_v1` (12c untethered):** Dropped from **`61.36%` -> `59.42%`** (`[58.45%..60.38%]`, `13/15` decks down, `b_black 21.74%`) ([stage2b_vine_h0_v1_c12_fresh_10000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/stage2b_vine_h0_v1_c12_fresh_10000.json)). Root cause was **5 compounding [vine_ppo.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/vine_ppo.py) bugs exposed once untethered** (plus `OBS`/`d512` ceiling): **(1)** `pg_mix_alpha=0.15` + `w_sub` baseline $V_w < V^\pi$ creates a negative inner product $\nabla_z V^\pi \cdot d < 0$ when a worse dominant arm exists above $V_w$, ratcheted across 6-cycle refreshes; **(2)** `composite_sell_buy` duplicates `action_id` and mis-credits forced follow-ups; **(3)** `actor_epochs=3` leaks probability mass out of unprobed legal actions; **(4)** `combat_anchor_kl` omits card picks (`pick_cards`); **(5)** `max_ep_steps=750` scores long winning econ runs as losses (`0.0`). | Halted at c12 | **Closed & Diagnosed:** Never run `vine_ppo` again until Tier 1A bugs are patched. |
| **Tier 1 *(KILLED @ 60.45% — Macro-Only VinePPO Closed)*** | **`vine_tier1_h0_v1` (12c bug-free macro VinePPO from `61.36%`):** Fixed all Tier 1A (`pg_mix_alpha=0.0`, no `composite_sell_buy`, `actor_epochs=1`, `max_ep_steps=2000`, joint `(action, picks)` combat KL, `bu_start_frac=0.0`) and Tier 1B zero-init `Policy`/`DISCARD` fixes. `branch_rmse` improved (`0.145 -> 0.134`) and combat KL stayed tight (`0.002–0.003`), **yet `10,000g` fresh (`seed=300000`) still slipped to `60.45%` `[59.49%..61.40%]`** (`ante=7.015`, `b_black 24.44%`, [tier1_vine_h0_v1_fresh_10000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/tier1_vine_h0_v1_fresh_10000.json)) — classic zero-sum deck drift (`b_red +6.9%`, `b_erratic -5.0%`, `b_painted -4.2%`). **Tripped `< 62.5%` kill gate:** `K=8` single-click full-run Bernoulli noise (`SE ≈ 15–20%`) + frozen `60%`-era combat + `OBS=9343` blind spots cannot break `61%`. Retain Tier 1A+1B code fixes and `61.36%` checkpoint (`vine_vine_stage2_h0_v1/last.pt`). | Completed (`12` cycles) | **KILLED CLEANLY:** Macro-only `H=0` VinePPO permanently retired; advance immediately to **Tier 2** (Obs/Preview upgrade + Joint Combat+Macro RL). |
| **Tier 2 *(2A DONE @ OBS=9487 -> ROUND MCTS KILLED -> 2B JOINT RL NEXT)*** | **0. `< 15 min` Round MCTS Gate *(KILLED)*:** `300g` paired `--search --search-batched` on `vine_vine_stage2_h0_v1/last.pt` scored **`62.33%` vs `63.67%` (`-1.33%`, `b_black 20%`, `2.32s/g`)** ([tier2_round_mcts_gate_300.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/tier2_round_mcts_gate_300.json)) — Round MCTS distillation killed cleanly.<br>**2A *(COMPLETED & VERIFIED)*:** Built Rust [discard_preview.rs](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/balatro/discard_preview.rs) (hypergeometric Flush/Straight/4oak/FH/Blue/Gold/Steel/Purple/Rebate odds + per-card discard EV + `run_history_ctx` Fool/GrosMichel/Ecto/Planets/Obelisk ties), added non-lethal `held_value` tiebreak in `tactical_preview.rs`, extended `obs.rs` to **`OBS_SIZE=9487` (`37` groups)**, added `DiscardEncoder`, `run_hist_proj`, `fool_proj` ([tactical.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/models/tactical.py), [policy.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/models/policy.py)), and `multi_glob_tokens=True` head transfer ([io.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/models/io.py)). `63/63` Rust tests pass; `antezero-sim-0.1.0` wheel rebuilt; `0.0` logit invariance verified ([tier2a_step0_parity_300.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/tier2a_step0_parity_300.json)).<br>**2B *(NEXT — Full-Episode Joint Combat + Macro CRN RL)***: Train Tier 2A (`OBS=9487`, `--multi-glob-tokens` ablation, unfrozen combat + Discard preview, fixed `e2a_v2` PPO clip/KL/critic) with boosted macro contrast (`crn_nonzero_std_frac >= 0.50`) so both combat/discarding and multi-ante shop trajectories learn together. | **Tier 2A done; 2B `~1–2 days`** *(with 45m fast screen first)* | **Tier 2A Pass:** Verified (`0.0` logit drift, `63` Rust + E0/E1 tests pass).<br>**Tier 2B Gate:** `45m` screen shows rising Discard/Blue-Seal/Black-Deck metrics + `crn_nonzero_std >= 0.45`; full run **`10,000g` fresh `>= 72%–80%`**, **`b_black >= 50%–65%`**. |
| **Tier 3 *(80% -> 90%+ All 15 Decks)*** | **Action Expressivity, Joint Search & Scaling:** Add `MOVE_HAND` / `SORT_HAND` sim actions, multi-step intra-shop + Combat Search on top of the `75–80%+` base policy + calibrated critic (`branch_rmse <= 0.12`), rolling de-scaffolding of `RustMaskGate` / forced solver overrides, and `d768` scaling only if `d512` saturates `< 85%`. | **`2–4 days`** *(only after Tier 2 clears `75%+`)* | **`10,000g` unassisted `>= 82%+`**, Search+Solver **`>= 88%–92%+`**, **`b_black >= 75%–85%+`**. |

### 4.2 Stage 1 & Diagnostic Tool Commands

```bash
# Stage 1 v2 (Option A — Pure SelectingHand Greedy-Labeled Replay + Strong Pick/Combat Supervision, < 15 min):
python -m training.behavior_clone \
  --name bu_hybrid_v2 \
  --weights training/weights/rl_d512_e2a_crn_v1/best.pt \
  --rl-replay-weights training/weights/rl_d512_e2a_crn_v1/best.pt \
  --rl-replay-samples 131072 --rl-macro-keep-prob 0.0 --rl-batch-size 512 \
  --rl-combat-coef 2.5 --combat-kl-coef 1.5 --pick-weight 2.5 \
  --preset d512 --macro-only --deck-reweight --slot-perm-aug \
  --epochs 6 --batch-size 1024 --lr 1e-4 --lr-min 1e-5 --muon-wd 0.05 --label-smoothing 0.05 \
  --eval-every 2 --eval-episodes 150

# Stage 1 v2 Gate Eval (1,500g raw + 300g diagnostic + BU disagreement audit, ~4 min):
python -m training.reinforcement.eval \
  --weights training/weights/bc_bu_hybrid_v2/best.pt \
  --episodes 1500 --seed 100000 --greedy-only --reorder-mask \
  --out-json tools/stage1_bu_hybrid_v2_raw_1500.json \
&& python -m tools.diagnose_failures \
  --weights training/weights/bc_bu_hybrid_v2/best.pt \
  --episodes 300 --out-json tools/diag_bu_hybrid_v2_300.json \
&& python -m tools.audit_bu_disagreement \
  --weights training/weights/bc_bu_hybrid_v2/best.pt \
  --out-json tools/stage1_bu_hybrid_v2_bu_audit.json

# Legacy Stage 1 v1 commands (kept for comparison):
python -m training.behavior_clone \
  --name bu_hybrid_v1 \
  --weights training/weights/rl_d512_e2a_crn_v1/best.pt \
  --rl-replay-weights training/weights/rl_d512_e2a_crn_v1/best.pt \
  --rl-replay-samples 131072 --rl-macro-keep-prob 0.15 --rl-batch-size 512 \
  --rl-combat-coef 1.5 --combat-kl-coef 1.0 \
  --preset d512 --macro-only --deck-reweight --slot-perm-aug \
  --epochs 6 --batch-size 1024 --lr 1e-4 --lr-min 1e-5 --muon-wd 0.05 --label-smoothing 0.05 \
  --eval-every 2 --eval-episodes 150

# Stage 1 Gate Eval (300g assisted + raw parity + BU disagreement audit, ~4 min):
python -m training.reinforcement.eval \
  --weights training/weights/bc_bu_hybrid_v1/best.pt \
  --episodes 300 --seed 100000 --greedy-only --reorder-mask --combat-solver \
  --out-json tools/stage1_bu_hybrid_v1_assisted_300.json \
&& python -m training.reinforcement.eval \
  --weights training/weights/bc_bu_hybrid_v1/best.pt \
  --episodes 300 --seed 100000 --greedy-only --reorder-mask \
  --out-json tools/stage1_bu_hybrid_v1_raw_300.json \
&& python -m tools.audit_bu_disagreement \
  --weights training/weights/bc_bu_hybrid_v1/best.pt \
  --out-json tools/stage1_bu_hybrid_v1_bu_audit.json

# Re-run BU Disagreement Audit on any new Stage 1 / Stage 2 checkpoint (~2 min):
python -m tools.audit_bu_disagreement \
  --weights training/weights/<RUN>/best.pt \
  --out-json tools/<RUN>_bu_audit.json

# 200-state x M=16 Multi-Rollout Critic Benchmark (~3 min):
python -m tools.bench_critic_mc \
  --weights training/weights/<RUN>/best.pt \
  --num-states 200 --worlds 16 --out-json tools/<RUN>_critic_mc.json

# Stage 3b Override-Stratified Macro-Vine ExIt (calibrated from ov10: no --compile in ex_it.py, ~18 min/cycle):
python -m training.reinforcement.ex_it \
  --name macro_vine_v2 \
  --weights training/weights/exit_macro_vine_offline_ov10/ckpt.pt \
  --preset d512 \
  --macro-vine-search --macro-search-max-ante 5 --macro-search-arms 4 \
  --macro-search-stage1-worlds 8 --macro-search-worlds 32 \
  --macro-search-horizon-antes 1 --macro-search-ent-thresh 0.70 \
  --macro-search-min-margin 0.03 --macro-search-se-mult 1.0 \
  --macro-search-max-per-game 12 \
  --cycles 16 --games-per-cycle 512 --concurrent-games 256 --max-search-workers 2048 \
  --distill-steps 10 --batch-size 2048 --microbatch-size 512 --override-frac 0.10 \
  --lr 1.5e-5 --lr-floor 5e-6 --distill-anchor-kl 0.50 \
  --ppo-updates 0 --eval-every 2 --eval-episodes 450 --eval-seed 100000

# Stage 3 Pre-ExIt Search Gate (CONFIRMED: 65.40% vs 61.90% Greedy on 1,000g at 2.20s/game):
python -m training.reinforcement.eval \
  --weights training/weights/rl_d512_e2a_crn_v1/best.pt \
  --episodes 1000 --seed 100000 --greedy-only --reorder-mask --compile \
  --macro-vine-search --macro-search-max-ante 5 --macro-search-arms 4 \
  --macro-search-stage1-worlds 8 --macro-search-worlds 32 \
  --macro-search-horizon-antes 1 --macro-search-ent-thresh 0.70 \
  --macro-search-min-margin 0.03 --macro-search-se-mult 1.0 \
  --macro-search-max-per-game 12 \
  --search-batch-games 128 --out-json tools/stage3_macro_relaxed_1000.json

# Final 3,000g Unassisted vs Assisted Parity Gate:
python -m training.reinforcement.eval \
  --weights training/weights/<FINAL>/best.pt \
  --episodes 3000 --seed 100000 --greedy-only --reorder-mask \
  --out-json tools/<FINAL>_raw_3000.json \
&& python -m training.reinforcement.eval \
  --weights training/weights/<FINAL>/best.pt \
  --episodes 3000 --seed 100000 --greedy-only --reorder-mask --combat-solver \
  --out-json tools/<FINAL>_assisted_3000.json
```

### Updated Milestone Checklist

- [x] **Phases 1–2 -> E0b -> E1b (`OBS=8512 -> 9343`):** `58.72%` (`5,000g`) / `61.47%` (`1,500g`) raw PPO baseline; proved pure PPO stalls at `~60–61%`.
- [x] **Step A Audit & Critic Benchmark:** Verified `rl_d512_e2a_crn_v1/best.pt` critic already hits `RMSE=0.1328` / **`88.6%` pairwise `ΔV` acc** (`on/off=0.102–0.104` at `M=16` floor, `bu_pool_b=0.1979`), and quantified 50-VOD BU macro divergence (`40.5%` top1, `$25+` `11.0% vs 4.1%`, skip `5.88% vs 0.86%`).
- [x] **Steps B & C (`bc_bu_macro_v1`, `vine_step_c_v1..v3`) & Step E (`W=8`) Pivot Falsified:** Proved `--macro-only` BC breaks combat (`0%` WR), fixed `vine_ppo` unweighted-PG leakage + deck + BlindSelect bugs, exposed `ent_coef=0.004` SNR drowning in `step_c_v3`, and proved `W=8, req_margin=0.012` search fails (`-16.67%`) due to Winner's Curse.
- [x] **Stage 1 (`bc_bu_hybrid_v1`, `bc_bu_hybrid_v2`) Falsified:** Proved combat-preserving BU BC works mechanically (`98.4%` combat top1), but standalone BU macro BC collapses to `18.93%` (`1,500g`, DAgger covariate shift holding `$20–$32`), and `78/22` hybrid `v1` hit `57.68%` (`5,000g`), `-1.0%` below RL baseline. Retained `bc_bu_hybrid_v1/best.pt` (`91.6%` BU top-3 macro recall) as Stage 3 `--proposer-weights`.
- [x] **Stage 3 Pre-ExIt Gate PASSED (`300g` + `1,000g` Confirmed):** Coalesced `W=8->32` Sequential Halving (`H=1`, `ent>=0.70`, `min_margin=0.03`, `se_mult=1.0`, `max=12`) hit **`66.33%` vs `61.33%` raw Greedy (`+5.00%`)** on `300g` and **confirmed at `65.40%` vs `61.90%` (`+3.50%`, `2.20s/g`, `overrides=579`) on `1,000g`** ([stage3_macro_relaxed_1000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/stage3_macro_relaxed_1000.json)).
- [x] **Stage 3b Gen 1 (`exit_macro_vine_v2`, 24 cycles) & Async FIFO `H=0` Teacher Gate:** `exit_macro_vine_v2/ckpt.pt` reached **`61.22%`** (`5k` `seed=100000`) and **`60.59%` `[59.63%..61.54%]`** on `10,000g` fresh (`seed=300000`, `ante=7.06`, `b_black=26.84%`) ([macro_vine_v2_last_fresh_10000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/macro_vine_v2_last_fresh_10000.json)), with `10/24` cycles rolled back by c7's `63.56%` noisy peak while `anchor_kl` decayed `0.0081 -> 0.00033`. Implemented the zero-copy Async FIFO `H=0` Full-Run Pool in [search.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/search.py) and [ex_it.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/ex_it.py) (`24.4k sps` microbench, `14.2k–15.0k sps` saturated pool), and gated both Gen 2 teacher candidates on `300g`: upgraded `H=1` hit `64.33%` vs `63.33%` (`+1.00%`, `3.07s/g`) ([stage3_upgraded_teacher_h1_300.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/stage3_upgraded_teacher_h1_300.json)) and Async `H=0` hit `61.67%` vs `61.00%` (`+0.67%`, `6.78s/g`, `292` overrides / `1,384` shops) ([stage3_async_h0_fast_300.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/stage3_async_h0_fast_300.json)). **Both missed the `>= +4.5%` Gen 2 ExIt gate** (`W=16` Bernoulli `SE ≈ 12.2pp` + downstream greedy shop inertia), so another multi-hour single-click ExIt run is **cancelled**.
- [x] **Stage 2a (`vine_stage2_h0_v1`, 7 cycles) & 10,000g Fresh Eval:** Fixed-SNR `H=0` VinePPO (`ent_coef=0.0002`, `pg_loss ~ -0.0020`, `branch_rmse 0.1646 -> 0.1487`) set a **new all-time `10,000g` fresh record (`seed=300000`) at `61.36%` `[60.40%..62.31%]`** (`+0.77%` over `60.59%`, `b_yellow 80.2%`, `b_blue 79.9%`, `b_green 67.8%`, `b_black 24.3%`) ([stage2_vine_h0_v1_c6_fresh_10000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/stage2_vine_h0_v1_c6_fresh_10000.json)), exposing the static `0.08` anchor rubber-band (`anch_kl` capped at `~0.011`) and `32k` critic replay `sps` cliff (`9.98k -> 4.19k`).
- [x] **Stage 2b (`vine_stage2b_h0_v1`, c12) Halted & Full First-Principles Audit Completed:** Untethered Stage 2b dropped **`61.36% -> 59.42%`** (`10k` fresh, `13/15` decks down, `b_black 21.74%`) ([stage2b_vine_h0_v1_c12_fresh_10000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/stage2b_vine_h0_v1_c12_fresh_10000.json)). Full audit exposed **5 [vine_ppo.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/vine_ppo.py) bugs** (`pg_mix_alpha=0.15` baseline-depression sign flip $\nabla_z V^\pi \cdot d < 0$, `composite_sell_buy` duplicate `action_id`, `actor_epochs=3` unprobed mass leakage, pick-blind combat anchor, `max_ep_steps=750` loss truncation) AND the **true `OBS=9343` / `d512` structural ceiling** (Small-vs-Big Blind tag commutativity, dropped Orbital hand, missing Fool target, 990-float single `glob` token, zero Discard preview + wrong `DISCARD` `hand_emb`, dead `count_emb` + order-blind `cumsum`, myopic 1-hand `shop_preview` bias).
- [x] **Tier 1 (`vine_tier1_h0_v1`, 12c) KILLED @ 60.45% (`10k` fresh):** Bug-free `H=0` macro VinePPO improved `branch_rmse` (`0.145 -> 0.134`) and held combat tight (`combat_anchor_kl=0.002–0.003`), yet `10,000g` fresh (`seed=300000`) finished at **`60.45%` `[59.49%..61.40%]`** (`b_black 24.44%`, [tier1_vine_h0_v1_fresh_10000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/tier1_vine_h0_v1_fresh_10000.json)) — failing the `< 62.5%` kill gate. **Decision:** Permanently retire macro-only `H=0` VinePPO on frozen `OBS=9343` / frozen combat; keep Tier 1A+1B code fixes and `61.36%` baseline (`vine_vine_stage2_h0_v1/last.pt`).
- [x] **Round MCTS `300g` Gate Killed (`62.33%` vs `63.67%`) & Tier 2A (`OBS=9487`) Implemented & Verified:** Round MCTS dropped `-1.33%` (`b_black 20%`, [tier2_round_mcts_gate_300.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/tier2_round_mcts_gate_300.json)), killing Round MCTS distillation cleanly. Implemented Tier 2A ([discard_preview.rs](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/balatro/discard_preview.rs), `obs.rs` `OBS_SIZE=9487` / `37` groups, `tactical_preview.rs` held-value tiebreak, `DiscardEncoder`, `run_hist_proj`, `fool_proj`, `multi_glob_tokens=True` migration): `63/63` Rust tests + `test_phase4.py` E0/E1 pass, wheel `antezero-sim-0.1.0` rebuilt, `0.0` step-0 logit invariance verified, `300g` step-0 eval `61.67%` ([tier2a_step0_parity_300.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/tier2a_step0_parity_300.json)).
- [x] **Tier 2B First Trial (`rl_tier2b_9487_joint_v1`, 30.8M steps) FAILED Gate @ `60.00%` (`10k` fresh) & Loss Replay Audit Completed:**
  - `rl_tier2b_9487_joint_v1/best.pt` scored **`60.00%` `[59.04%..60.96%]`** (`-1.36%` vs `61.36%`, `12/15` decks down, `b_black 23.24%`) ([tier2b_9487_joint_v1_fresh_10000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/tier2b_9487_joint_v1_fresh_10000.json)).
  - **4 verified run bugs caused collapse:** (1) `lr=1.5e-5` drove `kl=0.0070–0.0114` (`6×–9.5×` over `target_kl=0.0012`) while `kl_start=2000` locked `kl_factor=1.0`; (2) [anchor.py#L88](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/anchor.py#L88) `.clamp(-10, 10)` on `exp(ref_lp - cur_lp)` exploded `anchor_kl` to `3.62–4.07` & `grad_norm_muon` to `30.9`, while [ppo.py#L532](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/ppo.py#L532) passed live `self.pick_train` into the frozen anchor (both fixed: `.clamp(-3.0, 3.0)` and `pick_fn=None`); (3) `ent_coef=0.002 + macro_temp=1.15` drifted `ent 0.390 -> 0.454` with `50%` scraped-pool starts (`start_share=0.50`); (4) `--multi-glob-tokens` was off (`multi_glob_tokens=false`).
  - **Loss Replay Audit on `61.36%` Baseline (`tools/audit_losses.py`, `300g` across `b_black:120, b_nebula:60, b_plasma:60, b_anaglyph:60`, `seed=300000`, `185` losses, [loss_audit_stage2_h0_v1.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/loss_audit_stage2_h0_v1.json)):** **`66.5%` (`123/185`)** of all losses scored `0.70–0.99` of blind target (`0.0%` `<0.30` in `b_nebula/b_plasma/b_anaglyph` A4–6, `75.7%` `0.70–0.99`); **`51.1%` (`24/47`)** of `b_black` A1–2 deaths ended with `<= 1` joker (`21.3%` had `0` jokers, `57.4%` at `0.70–0.99`); **`36/185` (`19.5%`)** executed **unjustified mid-combat `SELL_JOKER` inside `SelectingHand`** (outside Verdant Leaf / Campfire, e.g. selling a joker right before dying at `0.82–0.96`); **`40/185` (`21.6%`)** spammed `REORDER_JOKERS` `>= 3×` in the final 12 steps (including playing 5-card hands with `Half Joker`).
- [x] **Clean Tier 2B 1-Hour Gate (`tier2b_9487_clean_v2`, 15.7M steps) FAILED Gate @ `60.40%` — Pure Sparse `P(win)` CRN PPO Permanently Retired:**
  - Textbook-clean optimization (`lr=2.7e-6`, `kl=0.0008–0.0014` tracking `target_kl=0.0012`, `ent=0.37–0.40`, `best.pt == ckpt.pt`; `multi_glob_tokens=False` since splitting `h0` scrambles single-glob warm-starts down to `3.3%`). Internal 300g eval (`seed=200000`) hit `63.3%`.
  - **`1,500g` fresh Gold Stake (`seed=300000`):** **`60.40%` `[57.90%..62.85%]`** (`mean_ante=7.11`, `blinds=20.29`, `b_black 29.0%`, `b_nebula 46.0%`, `b_zodiac 73.0%`) on both `best.pt` and `ckpt.pt` — flat vs `61.36%` baseline, tripping the `< 63.0%` kill gate.
  - **Decision:** Pure on-policy sparse `P(win)` CRN PPO is **permanently retired** after `>650M` steps confirmed the `~60–61%` ceiling.
- [x] **Step 3 Pre-Build Diagnostics Completed (`< 5 min`, Zero Training):**
  - **Test 1 — Frontier `Pass@16` Solvability Audit (`tools/audit_step3_gates.py`, `380g` greedy -> `193` lost seeds × `K=16` stochastic `T=1.0`, [step3_gates_stage2_h0_v1.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/step3_gates_stage2_h0_v1.json)):**
    - **Non-Black (`b_nebula`/`b_anaglyph`/`b_plasma`):** **`Pass@16 = 65.62%` (`63/96`)** (`>=2 wins = 56.25%` `54/96`, `mean_stoch_WR = 20.31%`). Implied `Pass@16` ceiling on these decks is already **`~85%`**, proving winning lines are largely inside existing policy support!
    - **`b_black`:** **`Pass@16 = 26.80%` (`26/97`)** (`>=2 wins = 20.62%`, `mean_stoch_WR = 6.89%`; implied `Pass@16 ~49%`). **`73.2%` of `b_black` losses solve `0/16` times**, proving a true policy-support / Ante 1–2 shop+discard discovery gap on Black Deck.
  - **Test 2 — Mid-Combat `SELL_JOKER` Counterfactual (`380g` paired exact seeds):**
    - Baseline greedy won `176/380` (`46.32%`), even though `62.3%` of losses (`127/204`) and `84.7%` of wins (`149/176`) sold a joker mid-round.
    - Blocking non-lethal mid-combat sells dropped WR to `173/380` (`45.53%`, `-0.79%`); **blocking ALL non-utility mid-combat sells crashed WR to `155/380` (`40.79%`, `-5.53%`; `b_black` `43/140 -> 32/140`)**. **Verdict:** Mid-combat `SELL_JOKER` is mostly load-bearing rental-tax / interest-threshold dodging once lethal or clear is secured — **DO NOT mask it.**
- [ ] **NEXT — Step 3A: Multi-Step Intra-Shop Sequence Search Gate + Frontier ReST-EM / Verified Distillation:**
  1. **Zero-training `<15 min` Search Gate:** Test multi-step shop sequence evaluation (joint `sell -> buy -> pack -> reroll -> end_shop` trajectories, plus Ante 1–2 `b_black` combat/discard refinement) on `0/16` `b_black` seeds & `300g` Gold Stake (`target >= +5%` overall, `b_black >= 40%+`).
  2. **Frontier ReST-EM (Verified Winning-Line Distillation):** Mine hard/greedy-lost frontier seeds with `Pass@16` + Search, verify winning branch points over resampled RNG streams (eliminating lucky-draw survivorship bias), and distill via anchored CE (`--no-mask-solver-actor`) directly toward `75%–80%+` greedy (`50%+` `b_black`).
- [ ] **Tier 3 (`80% -> 90%+` across ALL 15 decks):** `MOVE_HAND` / `SORT_HAND`, multi-step joint Combat + Macro Search on top of `75–80%+` policy + calibrated critic, rolling de-scaffolding, and `d768` only if `d512` saturates `< 85%`.

---

## 5. Forced Decisions, Heuristic Overrides, Pruning & De-Scaffolding Plan

> [!WARNING]
> **Architectural Principle:** Hard-coded action overrides and fixed priority rules are **temporary scaffolding** to patch `rl_d512_e1b_crn_v1`'s under-training on rare/phase mechanics (`DNA` `0%`, `Sixth Sense` `0%`, `Trading Card` `0%`, `Blueprint->Mail` `1%–13%`) and to lower variance inside Step C rollouts. **In Balatro, virtually no tactical or economy choice is universally optimal across all Joker/Tag/Deck/Blind contexts.** Keeping forced overrides permanently (especially alongside `actor_mask=0`, which freezes PPO actor gradients on those steps and caused unsupervised logit drift in `e2a_v2`) caps the policy below true superhuman play.

### 5.1 Complete Codebase Inventory (Newly Added & Pre-Existing)

#### A. Runtime Action Overrides (Directly Replace Neural Action / Picks)
| Mechanism & Location | What It Forces | Why It Is Suboptimal Near Superhuman Ceiling | Keep For Now? / How to Graduate |
|---|---|---|---|
| **Pre-Blind `Blueprint`/`Brainstorm` Copier Priority** (`--combat-solver`, [play.rs#L327-L424](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/solver/play.rs#L327-L424); legacy `--tactical-assist` [utility_swap.py#L250-L263](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/utility_swap.py#L250-L263)) | Hard priority **`Burglar > Cartomancer (if room) > Riff-Raff (if room) > Marble (if Hologram/Stone/License)`** on `ACT_SELECT_BLIND`. | Copying `Burglar` zeroes discards—crippling `Purple Seal`, `Mail`, `Trading`, `Yorick`, `Castle`, `Burnt`, `Hit the Road`, `Banner`, `Mystic Summit`, and `Delayed Gratification`; `Burglar` vs `Cartomancer` vs `no-copy` (e.g., sandbagging cash for `Bull`/`Bootstraps`, greeding `Blue Seals` with `Double`+`Investment`) is ~30–50% dynamic. | **Keep in Step C rollouts -> Step C/D:** emit all distinct utility targets (`no-swap` included) as competing candidate/MCTS arms, distill under `--no-mask-solver-actor`, retire override in **Step D**. |
| **Shop-Exit `Perkeo` & Discard `Mail > Burnt > Faceless` Copier Priority** ([play.rs#L425-L505](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/solver/play.rs#L425-L505); [utility_swap.py#L265-L291](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/utility_swap.py#L265-L291)) | Forces `Perkeo` on `ACT_END_SHOP` when consumables exist; forces `Mail (on match) > Burnt (Disc 1) > Faceless (>=3 faces)` on `ACT_DISCARD`. | Hard-coded `Mail > Burnt` forces `$5` cash over `+1` permanent hand level even when flush with `$80+` facing Ante 8 Boss; `Perkeo` interacts with slot/selling/`Observatory`/`Dagger` plans. | **Keep in Step C rollouts -> Step D:** convert to candidate arms + distill cleanly; drop forced override in **Step D**. |
| **Hand-1 `DNA` / `Sixth Sense` Solo Play** ([solver/mod.rs#L364-L371](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/solver/mod.rs#L364-L371), [L656-L661](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/solver/mod.rs#L656-L661), [L768-L842](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/solver/mod.rs#L768-L842); [play.rs#L893-L947](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/solver/play.rs#L893-L947)) | Forces solo `6` (`Sixth Sense`) or heuristic-top `DNA` card on Hand 1 (`hands_left >= 2`) whenever safety threshold passes (`safe_pace` / `disjoint lethal`). | Spending Hand 1 costs `$1` blind payout, can bloat thin decks, or sabotage `Card Sharp` / `Square` / `Obelisk` / `Vagabond`, and `Sixth Sense` picks the first `6` rather than optimal card. | **Keep in Step C rollouts -> Step D:** distill + `--no-mask-solver-actor`, retire override in **Step D**. |
| **Guarded Ante `<= 2` Discard Refinement & `Trading Card` Disc-1 Force** ([solver/mod.rs#L683-L725](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/solver/mod.rs#L683-L725)) | Re-chooses discard cards (or flips `DISCARD -> PLAY` on `safe_no_benefit_play`) in Antes 1–2; forces 1-card discard on Disc 1 with `Trading Card`. | Forcing 1-card `Trading` discard blocks multi-card digging when failing to hit a Flush/Straight risks immediate loss or when thinning a card hurts more than keeping draw equity. | **Keep in Step C rollouts -> Step D:** distill into actor + retire in **Step D**. |
| **Last-Hand Safety Guard (`hands_left <= 1`)** ([solver/mod.rs#L537-L581](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/solver/mod.rs#L537-L581)) | Overwrites non-lethal plays on literal last hand with lethal/reorder/rescue discard/`+15%` play. | Closest to zero-regret, though choosing *which* lethal subset (`Blue Seal` vs `Gold` vs `Glass`) or rescue discard still uses static weights without critic/VinePPO values. | **Keep through Step C** as safety floor, monitor guard rate -> test disabling cleanly in **Step D** once unmasked blunder rate `<0.1%`. |
| **Full Oracle Combat Takeover + Actor Gradient Masking (`--full-combat`)** ([solver/mod.rs#L292-L534](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/solver/mod.rs#L292-L534); [collector.py#L352-L358](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/collector.py#L352-L358); [crn_collector.py#L754-L760](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/crn_collector.py#L754-L760)) | Overrides *all* `SelectingHand` actions with 1-blind DP + zeroes `actor_mask=0`. | Proven in E2 (`48.0%` vs `62.7%` guarded): 1-blind myopic DP breaks `Vagabond`/`Midas`/`Green`/`Square`/`Ride the Bus`/`Obelisk`/`Bootstraps`, AND `actor_mask=0` caused unsupervised logit drift in `e2a_v2`. | **DO NOT USE `actor_mask=0` or `--full-combat` as final agent.** Keep `--no-mask-solver-actor` permanently; restrict solver inside rollouts to `full_combat=False`. |
| **Search Post-Override (`combat_solver` in `search.py`)** | Previously overwrote `r.action`/`r.picks` post-MCTS (`solver_controlled=True`). | **Resolved in E3:** injected as competing unforced arms via `extra_proposals` in [search.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/search.py); post-search clobber removed. | **Done;** retire remaining unsearched root `--combat-solver` bypass in **Step D**. |

#### B. Pre-Existing Search / ExIt Heuristics & Pruning Gates ([search.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/search.py), [mcts.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/mcts.py), [shop_preview.rs](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/balatro/shop_preview.rs))
| Mechanic & Location | What It Does | Hidden Ceiling Risk | How to Graduate |
|---|---|---|---|
| **`lethal_verb_guard`** (`default=True`, [search.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/search.py)) | Short-circuits `SelectingHand` on guaranteed lethal ONLY when `ga` is a `PLAY*`/generic `PLAY` miss (`h<=1.5` or `ACT_PLAY`, fixed in E3 so `DISCARD`/`SELL`/`USE_CONS` farming is preserved). | Uses Rust `play_masks[ht]` instead of searching `Blue Seal`/`Gold`/held-card trade-offs across alternative lethals. | **Disable in Step D/E** (`--no-lethal-verb-guard`) once actor `ACT_PLAY` / `h==1` misses vanish. |
| **`shop_beam_round_gate` & `_should_trigger_shop_beam`** ([search.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/search.py)) | All-hand risk-gated round MCTS active (`False`); `_should_trigger_shop_beam` skips weak tags unless `skip_prob >= 0.05`. | Still uses heuristic compute-allocation thresholds in legacy Shop-Beam (`conf < 0.85`). | Superseded on macro steps by Step C's Selective Full-Run VinePPO branch trigger (`entropy` / `margin`). |
| **Shop-Beam Filters, `should_hold_risk_gate`, Copier Caps, `_REORDER_ID`** ([search.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/search.py), [mcts.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/mcts.py)) | **Resolved in E3:** removed `<$8` reroll cap, `SELL_JOKER` slot gate, `+0.02*p_clr`, `should_hold_risk_gate`, and copier `[:2]` cap; fixed `991` CRN seed offset & `_BOSS_DELAYED_TAG_IDS`; unmasked `_REORDER_ID` and decoupled `_reorder_justified` from `shop_cap_ctx[15]`. | Clean; candidate caps only govern beam width (`--shop-beam-width`). | **Done.** |
| **`structural_order_suboptimal`** ([shop_preview.rs#L61-L125](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/balatro/shop_preview.rs#L61-L125)) | Observation hint encoding `Burglar > Cartomancer > Marble`, `Perkeo`, rightmost `Blueprint`/leftmost `Brainstorm`, and `+Mult -> xMult`. | Decoupled from search gating in E3; safe as observation feature. | Keep as observation hint. |

#### C. Symmetry Masks, Exploration Bias & Shaping Penalties
| Mechanic & Location | Classification & Effect | Ceiling Impact & Graduation Plan |
|---|---|---|
| **Static Joker Reorder Symmetry Mask (`--reorder-mask`)** ([order_mask.rs#L28-L162](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/balatro/order_mask.rs#L28-L162), [balatro/mod.rs#L845-L850](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/balatro/mod.rs#L845-L850)) | **True invariance reduction** (`AUTO_ADVANCE` in [balatro/mod.rs#L1156-L1187](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/balatro/mod.rs#L1156-L1187) skips 1-action clicks). | **KEEP permanently:** strictly errs toward `"may matter"` (any copier, duplicate ID, face-down joker, `Dagger`, `>=6` jokers, non-commutative passes, `Oops` + end-round odds). Also deduplicate/mask strict identity `REORDER_JOKERS` moves inside RL/VinePPO so length-farming is impossible. |
| **`RustMaskGate` (`rust_mask`)** ([policy.py#L726-L862](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/models/policy.py#L726-L862)) | **Learned option gate**, *not* a forced override: network outputs `gate_z` to pick Rust `play_masks[ht]` vs neural `pick_cards`. | **KEEP:** fully differentiable via actor head (`gate_z < 0` delegates to `pick_cards`). |
| **`shop_preview_lr_mult = 15.0` & `toggle_cost = 0.002` / `lethal_generic_play_penalty = 0.02`** ([optim.py#L91](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/models/optim.py#L91), [crn_collector.py#L954-L956](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/crn_collector.py#L954-L956)) | `shop_preview_lr_mult=15.0` helped `e2a_v2` explode `act_jmove_share` (`1.2% -> 3.8%`) via identity-blind `shop_reorder_bias`. `toggle_cost > 0` on valid swaps nudges away from rare non-copier scoring swaps. | **Step A:** Set `shop_preview_lr_mult = 1.0`, `toggle_cost = 0.0` (penalize ONLY strict no-ops `ro_unneeded`), and retire `lethal_generic_play_penalty` once actor misses vanish. |
| **`--skip-explore-prob` (`0.10`)** ([collector.py#L33-L45](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/collector.py#L33-L45), [crn_collector.py#L654-L726](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/crn_collector.py#L654-L726)) | Off-policy exploration boosting skips on 10 whitelisted tags. | Ignores situational tags outside the 10-tag list (`economy`, `double`, `skip`, `juggle`, `boss`) and adds variance. | **Set `--skip-explore-prob 0.0`** once Step B's BU Macro prior + Step C's Full-Run CRN `BlindSelect` probes discover skip values across all tags naturally. |

### 5.2 Graduated Transition Protocol (Zero-Regression De-Scaffolding)

1. **Expose -> Don't Clobber:** Keep all tactical heuristics (`Burglar`/`Cartomancer`/`Perkeo`/`Mail`/`Burnt`, `DNA`/`Sixth`/`Trading`) as optional **MCTS / VinePPO candidate arms** evaluated by full-run `Q_K(s, a)` rather than post-search overrides or `actor_mask=0`.
2. **Always Train Actor Under `--no-mask-solver-actor`:** Never repeat `e2a_v2`'s unsupervised drift; pair any rollout combat assist with direct actor distillation + VinePPO advantage updates on macro states.
3. **Hard Graduation Gate in Step D:** Promote checkpoints ONLY on **`3,000g–5,000g` purely unassisted (`--combat-solver` OFF, `--no-lethal-verb-guard`, keeping only invariant `--reorder-mask`)** parity once `unassisted_greedy >= assisted_greedy - 0.5%`.


---

### Step 3A Implementation & Gate Benchmarks (Multi-Step Intra-Shop Sequence Search)

- **Code & Unit Verification:**
  - Added `--macro-shop-seq`, `--macro-seq-depth`, and `--macro-early-blind-ante` in `training/reinforcement/search.py` and `training/reinforcement/eval.py`.
  - `_build_macro_seq_plans_batch` unrolls Greedy's deterministic shop line up to `macro_seq_depth` and expands diverse deterministic root shop sequences (`SELL_JOKER -> BUY -> END_SHOP`, `BUY -> END_SHOP`, `REDEEM -> BUY -> END_SHOP`, plus length-1 `END_SHOP`, `REROLL`, `OPEN_*` without hidden-RNG peeking). `step_macro_vine_pool` executes the prefix inside `_mv_vec` (`seq_pos`), and `_finalize_macro_vine_job` caches confirmed suffix steps into `self._active_seq_plan[game_id]`.
  - Full `testing/test_phase4.py` suite (including `test_step3a_macro_shop_sequence_and_plan_cache`) passed (`ALL PHASE 4 TESTS PASSED!`, `1m22s`).
- **`b_black` 97-Seed Attribution (`tools/frontier_193_seeds.json`, Greedy `0/97`):**
  - `CombatSolver(full_combat=False)` (surgical): **`10/97 (10.31%)`**, `mean_ante=3.38`, `counts=[1, 18, 425, 0]`.
  - `CombatSolver(full_combat=True)` (Ante `<= 2` CRN-24 discard sim): **`7/97 (7.22%)`**, `mean_ante=3.23`, `counts=[5, 1313, 882, 45]` (worse due to macro-blind play/discard overrides).
  - `Pass@16 (macro_temp=1.18)`: **`32/97 (32.99%)`** `>=1` win (`>=2`: `24/97 = 24.74%`, `mean_stoch_WR=8.38%`), `65/97 (67.0%)` still `0/16`.
- **Gate 1 — 193 Greedy-Lost Frontier Seeds (`tools/step3a_frontier_193_gate.json`):**
  - `vine_vine_stage2_h0_v1/last.pt` + Step 3A (`macro_shop_seq=True`, `depth=3`, `early_blind_ante=2`, `arms=5`, `W=8->24`, `H=1`, `ent=0.60`, `min_margin=0.03`, `se_mult=1.0`, `max_per_game=14`, `compile=False`, coalesced `n_conc=128`):
    - **Overall solved: `22/193 (11.40%)`** in `261.3s` (`1.35s/game`), `shop_searches=1287`, `overrides=153`, `seq_plan_uses=45`.
    - `b_black`: **`7/97 (7.22%)`** (`mean_ante=3.32`); `non_black`: **`15/96 (15.63%)`** (`b_nebula 6/34 = 17.65%`, `b_anaglyph 6/33 = 18.18%`, `b_plasma 3/29 = 10.34%`).
- **Gate 2 — Balanced 300g Paired Gold Stake (`tools/step3a_paired_300_gate.json`, `seed=100000`):**
  - **Greedy:** **`61.67%`** (`mean_ante=7.10`, `b_black=30.00%`, `b_nebula=25.00%`, `b_anaglyph=60.00%`, `b_plasma=55.00%`).
  - **Step 3A Search:** **`65.67%` `[60.13%..70.81%]`** (`mean_ante=7.37`, `blinds=20.78`, `shop=3393`, `overrides=240`, `leth_fix=57`, `skip=69/4243 (1.6%)`, `rerolls/g=25.3`, `741.0s` = `2.47s/game`).
  - **Delta:** **`+4.00%`** overall; **`b_black 30% -> 40% (+10%)`**, **`b_nebula 25% -> 55% (+30%)`**, `b_ghost +15%`, `b_anaglyph/b_red/b_zodiac +10%`; offsets from `b_plasma (-15%)`, `b_checkered (-10%)`, `b_green (-10%)`.
- **Takeaway & Next Gate Recommendation:**
  - Step 3A hit the **`b_black >= 40%`** gate (`40.00%`) and matched single-step relaxed search speed (`~2.47s/game`, `+4.00%` paired lift) while unlocking `45` multi-step suffix plan executions on the frontier. However, it stopped just short of the `>= +5.0%` overall lift gate (`+4.00%` vs `>= +5.0%`), largely due to `se_mult=1.0` (`W=24`) regressions on `b_plasma`/`b_checkered` and still testing without surgical `--combat-solver`.
  - Before running Step 3B Frontier ReST-EM, run a fast paired `300g` verification with **`--combat-solver` (`full_combat=False`, proven `+10.31%` on `b_black` greedy losses) + `--macro-search-se-mult 1.25 --macro-search-worlds 32`** (or `H=0` on Ante `<= 2`) to test if combining surgical combat + tighter SE search clears `>= +5.5–7.0%` (`67%+`) cleanly; if yes, launch Frontier ReST-EM (`T=1.18` `Pass@K` filtering + Step 3A Search overrides on frontier seeds).

### 4.4 Step 3B Closure & Falsification Findings (Why Pass@K, BU-BC & Shared-Trunk ExIt Stalled — And Why State-Gated Dual Adapters + Dense Combat Are Next)
Exhaustive falsification tests (`10,000g` fresh `seed=300000` and paired `300g–600g` ablations) cleanly closed 4 dead ends:
1. **Paired Combat + Step 3A Gate (`step3a_combat_se125_300_gate.json`):** Adding `--combat-solver` (`full_combat=False`) + `se=1.25` to `vine_vine_stage2_h0_v1/last.pt` dropped Greedy `61.67% -> 58.67%` (`-3.00%`) and Search `65.67% -> 62.33%` (`-3.34%`). Global `--full-combat` (`full_combat_300_gate.json`) crashed `61.67% -> 44.67%` (`b_blue` `80%->50%`, `b_plasma` `50%->20%`), and even scoped purely to **Ante 1** (`bench_fc_ante_scoped.py`, `600g`), `fc_ante1_all` scored `61.00%` vs `61.83%` raw and **increased Ante 1 deaths `28 -> 42` (`+50%`)**. The NN's own `SelectingHand` policy already outperforms static Rust heuristics on random seeds.
2. **Frontier ReST-EM on `Pass@K` (`frontier_rest_em_v1..v3`, KILLED):**
   - `frontier_rest_em_v2` (c1): `61.20%` (`1,500g` fresh).
   - `frontier_rest_em_v3` (6 cycles, `2h`, 3-stage paired CRN `6->16->32`, `se>=1.75`): yielded only `77` verified overrides total across 6 cycles (`1.72%` pass rate), so `94–98%` anchor self-distillation drifted to **`60.47%` best / `60.07%` last** (`10,000g` fresh `seed=300000`, `b_black 24.14% / 20.99%`).
   - Root cause proven in [probe_prefix_black0.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/probe_prefix_black0.json): BOTH `Single-Click` (`2/96 = 2.08%`) AND `Visible-Cluster` (`2/96 = 2.08%`) CRN verification on `Pass@16` (`T=1.15`) sit at the null noise floor (`mean_q_pass=0.566 < mean_q_greedy=0.578`). Stochastic policy sampling rescues hard seeds via downstream RNG variance, not locally repeatable superior moves.
   - Meanwhile, `Hot Pass@32` (`T=1.35`) rescued only `12/64 (18.8%)` of `0/16` `b_black` seeds, leaving `52/97` unsolved — `52.5%` (`21/40`) dying in Ante 1 (`3 Hands, 2 Discards`).
3. **Offline BU Macro Modular & Proposer Tests (CLOSED):**
   - `test_modular_and_a1_combat.py` (`300g`): Keeping `stage2` Combat untouched + swapping `bc_bu_macro_v1` for Macro scored **`2.00%`** (macro covariate shift); swapping `bc_bu_hybrid_v1` scored **`60.67%`**.
   - `step3a_bu_prop_se125_300.json`: Adding `--proposer-weights bc_bu_hybrid_v1/best.pt` to Step 3A Search slowed search (`3.71s/g`) and scored weaker (`63.00%` vs `65.67%`).
4. **Sole Verified Breakthrough Mechanism Still Untapped in ExIt:** **Raw Step 3A Search (`--macro-vine-search --macro-shop-seq --macro-seq-depth 3 --macro-early-blind-ante 2`)**, which scored **`65.67%` (`+4.00%`, `b_black 40%`, `b_nebula 55%`, `2.47s/g`)** on `300g` and yields `~400–450` verified multi-step overrides per `512` games (`25×` more than `Pass@16` ReST-EM).

### 4.5 Next Architecture: State-Gated Dual Adapters (`MacroLoRA` + `Dense CombatLoRA`) -> `75%` -> `90%+`
Every prior attempt to fine-tune the `43M` shared trunk on macro overrides suffered **shared-trunk combat interference** or **`95%` anchor dilution**. To break toward **`90%+` across all 15 decks (`b_black 80–90%+`)**:
1. **Step 4A (In Progress) — State-Gated `MacroLoRA` (`macro_lora_rank=32`) + Step 3A ExIt (`exit_macro_lora_v1`):**
   - `GatedLoRA` across all `12` encoder layers + `verb_head` + `glob_head`, scaled strictly by `is_macro` (`BlindSelect / Shop / Pack`), guarantees **`SelectingHand` combat and `v_dist` are `100.000%` bitwise invariant**.
   - Distill Step 3A Search overrides (`override_frac=0.50`, `macro_only_actor=True`, `distill_anchor_kl=0.15`, `AdamW` on `~3.18M` LoRA params only).
   - **Pass Gate (`3 cycles`, ~1h + `1,500g` fresh `seed=300000`):** Must beat `61.36%` baseline (`>= 63.0%+` greedy after 3 cycles, targeting `65–70%+` across compounding cycles).
2. **Step 4B (Next — Fixing `b_black` & Activating `OBS=9487`) — Blind-Level Dense `CombatLoRA`:**
   - Why `tier2b_9487_clean_v2` stalled at `60.40%`: `OBS=9487`'s `9` zero-initialized `DiscardEncoder` / `run_hist_proj` / `pick_step_emb` layers never trained under `15M` sparse `P(win)` PPO (`lr=3e-6`).
   - Train a **`SelectingHand`-gated adapter + unfrozen `DiscardEncoder` (`is_combat`)** on short **`3–5` step Blind-Level CRN Rollouts** (`Ante 1–4`, `40% b_black`, `K=16`, `40×` faster & `4×` lower variance than 250-step `P(win)`), directly optimizing `P(clear_blind) + 0.04 * hands_left + 0.02 * seals + 0.015 * econ`.
   - **Pass Gate (`1,500g` fresh):** Cut `b_black` Ante 1 deaths `>= 30%`, lift `b_black >= 40%->60%+` without degrading `b_blue`/`b_yellow`.
3. **Step 4C (`75% -> 90%+`) — Joint `(CombatLoRA + MacroLoRA)` Compounding ExIt + Test-Time Lookahead (`H=2 / H=0` on Ante `1–4`, `OBS=9487 --multi-glob-tokens` student distillation if capacity-bound).**

### 4.6 Verified Findings: `exit_macro_lora_v1/v2` `3,000g` Fresh Gate & Step 4B `CombatVine` Validation
1. **Step 4A `MacroLoRA` (`3,000g` Fresh `seed=300000`) Failed Promotion Gate:**
   - `exit_macro_lora_v1/best.pt`: **`60.93%`** `[59.17%..62.66%]` (`mean_ante=7.05`, `blinds=19.93`, `b_black=25.00%`; `tools/exit_macro_lora_v1_best_fresh_3000.json`) — did not clear the `61.36%` (`10,000g` fresh) [last.pt](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/weights/vine_vine_stage2_h0_v1/last.pt) baseline (`62.00%` on `1,500g` was sample variance).
   - `exit_macro_lora_v2/best.pt` (with protected override retention `1,696` overrides, `anchor_kl=0.021–0.040`, `--macro-shop-seq`, `--macro-early-blind-ante 2`): **`58.93%`** `[57.16%..60.68%]` (`-2.43%`, `b_plasma 54.95% -> 44.50%`, `b_ghost 70.31% -> 62.00%`, `b_green 67.77% -> 59.50%`; `tools/exit_macro_lora_v2_best_fresh_3000.json`).
   - **Verified Root Causes (`replay.pt` + `search.py`):**
     - `ex_it` self-play (`search_win = 54.69%–58.59%`) underperformed greedy (`61.33%`).
     - `--macro-early-blind-ante 2` with `H=1` Goodharted an OOD critic (`V` saw `<0.8%` skips on-policy, and `big_tag_delta`/`tag_hand_emb` are fresh zero-init weights): `BlindSelect` generated **`346 SKIP_BLIND` vs `25 SELECT_BLIND` overrides** (`+0.145` predicted `q_search - v_prior`), while `Shop(ov)` nearly doubled `REROLL` (`7.89% -> 14.67%`) and `END_SHOP` (`10.41% -> 16.25%`).
     - `lethal_guard_fixes` set `overrode_greedy=True` on **`500` `SelectingHand` (`PLAY`) rows** (`~30%` of the `1,696` overrides), which `macro_only_actor=True` masked to zero gradient while `override_frac=0.35` still drew from them.
2. **Step 4B Zero-Training `CombatVine` (`1-Blind CRN`, `Ante 1–4`, `K=16`, `se_mult=1.5`) Passed Falsification (`+3.00%`):**
   - Implemented in [combat_vine.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/combat_vine.py) and CPU-tested in [test_combat_vine.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/testing/test_combat_vine.py) (`ALL COMBAT VINE CPU TESTS PASSED!`).
   - Paired `300g` (`seed=100000`, `tools/step4b_combat_crn_300.json`) on `vine_vine_stage2_h0_v1/last.pt`: **`61.33%` vs `58.33%` Greedy (`+3.00%`)**, `mean_ante 6.87 -> 7.03`, `blinds 19.38 -> 19.87`, Ante 1 deaths `20 -> 16` (`-20%`), Ante 6 deaths `20 -> 12` (`-40%`), `b_black 20.0% -> 25.0%`, `b_plasma 60.0% -> 70.0%`, `b_anaglyph 25.0% -> 30.0%`, `b_red 45.0% -> 55.0%` (`394` overrides / `2,143` probes, `mean_override_margin=+0.0616`: `force_discard=162`, `force_play=84`, `solver_full=77`, `stoch=71`).
3. **Next Priority Toward `90%+`:**
   - **Step 4B (`CombatLoRA`):** Add orthogonal `SelectingHand`-gated `combat_lora_rank` (`is_combat = sc[:, 1] > 0.5`) + unfreeze `discard_enc`/`pick_step_emb`/`pick_pos_gate`/`sel_*`/`tactical` (activating the fresh `OBS=9487` layers); distill verified `CombatVine` `K=16` CRN overrides + exact `SelectingHand` anchor KL on non-override states (`0%` `Macro` drift), gated on `3,000g` fresh (`seed=300000`).
   - **Step 4A Fix (after Step 4B):** Filter stratified `override_frac` strictly by `(overrode & actor_mask)`, remove `--macro-early-blind-ante` / `--macro-shop-seq` `H=1` critic Goodharting, and evaluate Macro counterfactuals without noisy `ex_it` non-override targets.

---

### 4.7 Major Breakthrough: `"CASH_OUT"` Bug Fix, Clean `bc_bu_macro_v2` IBRL Proposer (`+7.34pp` Pure Macro!), & `crn_collector.py` Fixes

1. **Critical Bug Fixed — Missing `"CASH_OUT"` in `_MACRO_FAMILY_NAMES` (`training/behavior_clone/train.py:41-56`):**
   - `state_bridge.py` emits `CASH_OUT` inside `RoundEval` with `shop_clean=True`. Every prior `--macro-only` BU BC run (`bc_bu_macro_v1`, `bc_bu_proposer_v1`, `bc_bu_hybrid_v1/v2`) **dropped 100% of `CASH_OUT` labels while keeping `SELL`/`USE_CONS`**, teaching the model to liquidate jokers inside `RoundEval` (up to `12` `SELL_JOKER` calls in a single game).
   - Fixed by adding `"CASH_OUT"` to `_MACRO_FAMILY_NAMES` and bumping `CACHE_SCHEMA_VERSION = 10` (all `496` BU VODs recompiled with Dec 18 Rust obs fixes).
2. **`bc_bu_macro_v2` (`6` epochs from `v4_econ/best.pt`, `train=103,301 / val=12,001`):**
   - Val exact full acc **`65.51%`**, Top-1 **`69.04%`** (`Top-3 = 93.85%`), **`CASH_OUT = 91.29%`**, **`Ante 1 = 76.80%`**, `SKIP_BLIND = 29.17%`.
   - Live `450g` phase-split (`Macro=bc_bu_macro_v2`, `Combat=v4_econ`, `seed=300000`): **`9.78%`** (`4.4×` jump over broken `bc_bu_proposer_v1` `2.22%`, `RE SELL: 21 -> 0`), still suffering pure-BC covariate shift standalone.
   - Same-origin linear weight merge sweep (`450g`, `seed=300000`): `α=0.10 -> 59.56%` (`b_black=36.67%`), `α=0.20 -> 56.44%`, `α=0.30 -> 45.78%`, `α=1.00 -> 9.78%`.
3. **IBRL Macro-Vine Paired `300g` Breakthrough (`tools/gate_ibrl_bumacrov2_300.json`, `seed=100000`, `round=0`):**
   - Greedy (`v4_econ/best.pt`): **`59.33%` `[53.69%..64.74%]`**, `ante=7.05`, `blinds=20.09`.
   - Search (`v4_econ/best.pt` + **`bc_bu_macro_v2` Proposer** + **`critic_lcb_beta=0.5`**, `arms=5`, `K1=8->K2=32`, `H=1`, `max_ante=5`, `ent=0.70`, `min_margin=0.03`, `se_mult=1.0`, `max_per_game=12`): **`66.67%` `[61.15%..71.76%]` (`+7.34pp`!)**, `ante=7.43 (+0.38)`, `blinds=21.01 (+0.92)`, `shop=3,300` (`11.0/g`), `overrides=271` (`0.90/g`, `8.2%`), `skip=71/4279 (1.7%)`, `rerolls/g=25.5`, **`3.96s/game`**.
   - **Per-deck deltas:** `b_nebula 30->55% (+25pp)`, `b_painted 60->85% (+25pp)`, `b_anaglyph 50->70% (+20pp)`, `b_plasma 50->65% (+15pp)`, `b_checkered 60->75% (+15pp)`, `b_black 30->45% (+15pp)`, `b_erratic +10pp`, `b_yellow +10pp`, `b_magic +5pp`, 4 tied, `b_red -10pp`, `b_green -20pp`.
4. **`crn_collector.py` RAM Leak Fix + Zero-Interference Phase-Split RL (`--train-phase macro|combat|all`):**
   - Fixed `30.5 GB` RSS swap leak via `--dapo-drop-zero-frac`, `_pending_counts`, and `block_size=32` (`float32` kept for exact voucher IDs/blind chips). Verified live in `macro_dapo_v1`: flat `14 GiB / 30 GiB`, `Swap: 2.3 MiB`, `crn_nonzero_std_frac=0.91`.
   - `macro_dapo_v1` unblocked `SKIP_BLIND` (`nll 28.125 -> 3.164`, `top3=100%`), but `--unblock-skip-prob 0.08 --skip-explore-prob 0.15` over-skipped (`9.2%`) and tracked `~59–60%` live (killed early).
5. **Verified Gen 1 Result — `exit_ibrl_bu2_v1` (`4c × 240g`, `1h 11m`, NEW ALL-TIME RAW RECORD!):**
   - Inline `300g` (`eval_seed=200000`): **`61.67% (c0) -> 63.33% (c1) -> 64.67% (c2) -> 65.00% (c3, best.pt)`**, `c4` rolled back (`61.33%`); `kl=0.055`, `anch=0.000055`, `agree=98.7%`, `vl 1.959 -> 1.846`, `oof_brier 0.0995 -> 0.0957`.
   - **Verified `10,000g` fresh raw (`seed=300000`, `tools/exit_ibrl_bu2_v1_best_raw_10000.json`):** **`61.76%` `[60.80%..62.71%]`**, `ante=7.09`, `blinds=20.15` (**`+0.74pp`** over `v4_econ` raw `61.02%`; **`+0.26pp`** over `v4_econ + combat-solver` `61.50%` purely raw!). Top deck gains: `b_red +4.65pp`, `b_zodiac +3.90pp`, `b_nebula +3.75pp`, `b_yellow +2.70pp`, `b_magic +2.55pp`, `b_blue +1.95pp`, `b_abandoned +1.65pp`, `b_black +0.30pp`.
   - **Replay audit (`8,325` searched macro states, `707` overrides):** `SELECT_BLIND -> SKIP_BLIND: 140` (`20%` of all overrides, `p90 dQ=+0.0792`), plus balanced `Shop`/`Pack` overrides (`OPEN/BUY/END_SHOP/REROLL/REDEEM/PICK`). However, `macro_shop_bias` `row0=1.0132 / row1=-0.9604` barely moved (`SKIP_BLIND` NLL still `28.125`, `END_SHOP@$25+` still `3.7%` vs `11.0%` BU) because `lr=5e-6, c_scale=2.0, anchor_kl=0.25` was overly conservative (`anch=0.000055`).
6. **Verified Gen 2 Result — `exit_ibrl_bu2_v2` (from `ibrl_bu2_v1/best.pt`, `4c × 240g`, `54m`, REJECTED):**
   - Aggressive settings (`--c-scale 4.0 --lr 1.5e-5 --lr-floor 5e-6 --distill-steps 80 --distill-anchor-kl 0.15`) dropped `pick_acc 1.000 -> 0.970`, raised `pick_ce 0.357 -> 0.574`, dropped `agree -> 97.2%`, rolled back on `c2` and `c3`, and scored **`59.91%` `[58.95%..60.87%]`** raw on `10,000g` fresh (`seed=300000`, `-1.85pp` vs `ibrl_bu2_v1` `61.76%`).
7. **Verified `30,000g` Fresh (`seed=300000`, `±0.55pp` CI) Reality Check & Root-Cause Discovery:**
   - **`v4_econ/best.pt` raw:** **`60.92%` `[60.36%..61.47%]`** (`ante=7.06`, `blinds=20.07`, `b_black=25.25%`).
   - **`ibrl_bu2_v1/best.pt` raw:** `60.62%` `[60.07%..61.17%]` (`-0.30pp`, `b_black=26.15%`). (`10k` `61.76%` was sample variance.)
   - **`ibrl_bu2_v3/ckpt.pt` raw (`6c`, `lr=6e-6`, `c_scale=2.5`, `300g` inline reported `63.67%`):** **`60.08%` `[59.52%..60.63%]`** (`-0.84pp`, `b_black=23.70%`).
   - **Smoking-Gun Drift Audit (`diagnose_v3_drop.py`):** Even with `--macro-only-actor`, **`COMBAT (SelectingHand)` drifted *MORE* than `MACRO`** (`mean_KL=0.01267`, `p95=0.06680`, `top1_agree=96.73%` vs `MACRO mean_KL=0.01118`, `top1_agree=97.22%`)! Module drift: **`enc L2=0.7707` (`20×` larger than `verb_head 0.0377`)**, `v_dist=0.3525`, `critic_folds=0.1050`, `aux=0.0654`, `sel_q=0.0511`.
   - **Root cause:** `ex_it.py` hardcoded `value_weight=0.10, aux_coef=0.10, pick_weight=1.0` with **no CLI flags** — so unanchored `vl`/`aux` updates and `pick_ce=0.538` (`9×` larger than `policy_kl=0.060`, including `263` `PLAY*` rows inside `is_full_search` and `PICK_0..4`/`USE_CONS_0` outliers) hijacked the shared `enc` trunk while `anchor_kl` only protected `policy_kl`!
   - **Verified `ibrl_v3_clean_macro` (`--value-weight 0.0 --aux-coef 0.0 --pick-weight 0.0 --distill-anchor-kl 0.50`, `30,000g` fresh `seed=300000`):** **`60.57%` `[60.02%..61.12%]`** (`ante=7.05`, `b_black=25.30%`) — cutting the trunk-corruption drop more than in half (`-0.84pp -> -0.35pp`) vs `ibrl_bu2_v3`, proving `vl`/`aux`/`pick_ce` was corrupting `enc`, **yet soft `KL(pi_search || pi_theta)` still gave zero net lift.**
   - **Verified `900g` Paired IBRL Macro-Vine Proof (`v4_econ` + `bc_bu_macro_v2`, PURE MACRO `round=0`):**
     - `300g` (`seed=100000`): `59.33% -> 66.67%` (`+7.33pp`, `3.96s/g`, `ov=271/3300`)
     - `600g` (`seed=300000`): `64.50% -> 67.83%` (`+3.33pp`, **`2.75s/g`**, `ov=509/6558`)
     - **Combined `900g` paired:** **`62.78% -> 67.44%` (`+4.67pp`, `+42` net wins!)** (`b_abandoned +25pp`, `b_nebula +22.5pp`, `b_magic +12.5pp`, `b_zodiac +10pp`, `b_blue +5pp` on `600g`). Note: `b_black` dropped `35% -> 27.5%` on `600g` (`H=1` critic reliance in Antes 1–2).
   - **Verified `dpo_ibrl_macrolora_v1` (`rank=32`, `2,044` `K=32` CRN pairs, `COMBAT/V = 0.00e+00`, `30,000g` fresh `seed=300000`):** **`59.92%` `[59.37%..60.48%]`** (`-1.00pp`, `b_black=24.95%`). `val_dpo` hit `97.6%` (`margin=+25.9`), **yet held-out `raw_flip_acc` stayed `0.9%–2.0%` (`skip=0.0%–4.8%`, `shop=1.1%`) while `keep_agree` dropped `99.96% -> 94.9%` (`keep_kl=0.024`).** Memorizing `1,591` pairs over `9,487`-d obs didn't flip held-out winners and drifted `5.1%` of non-overrides.
   - **Verified `train_ibrl_gate.py` (`20,350` `a_RL != a_BU` `K=32` CRN pairs across `v1+v2+v3` replays):**
     - `SKIP_BLIND` (`n=49`): **`mean_dq = +0.0159`** (ONLY positive disagreement family!).
     - `SHOP/PACK` (`n=20,301`): `mean_dq = -0.0148` (`frac > 0 = 39.9%`, `frac >= +0.03 = 10.3%`, `frac <= -0.03 = 24.7%`).
     - Neural binary `ΔQ` gate held-out `val`: `AUC_bin = 0.692`, `AUC_dq = 0.555`, `top10 mean_dq = -0.0010` to `-0.0060` (still negative!).
     - **Major Scientific Takeaway:** The `+4.67pp` (`62.78% -> 67.44%`, `900g` paired, `2.75s/g`) `IBRL Macro-Vine` edge comes from **exact-sim `K=32` rollouts selecting the winning `10.3%` tail of `bc_bu_macro_v2` proposals** — which is **NOT linearly predictable from `v4_econ`'s current single `512`-d `ro` vector**, explaining why all 5 offline/ExIt distillation methods (`v1/v2/v3/v3_clean/dpo`) stalled at `59.9%–60.6%`!
   - **Verified `6-for-6` Positive IBRL Macro-Vine Benchmark Suite (`bc_bu_macro_v2` proposer, `E=5` LCB `beta=0.5`, `H=1` except Test B):**
     | Benchmark (`seed`) | Base | Config | Greedy | Search | Delta | `ante` | `s/g` | `b_black` |
     |---|---|---|---:|---:|---:|---:|---:|---:|
     | `gate_ibrl_bumacrov2_300` (`100k`) | `v4_econ` | `A5, max=12, ent=0.70, W=8->32, round=0` | `59.33%` | `66.67%` | **`+7.33pp`** | `7.05->7.43` | `3.96s` | `30->45%` |
     | `gate_ibrl_bumacrov2_fresh_600` (`300k`) | `v4_econ` | `A5, max=12, ent=0.70, W=8->32, round=0` | `64.50%` | `67.83%` | **`+3.33pp`** | `7.23->7.43` | **`2.75s`** | `35->27.5%` |
     | **`gate_ibrl_a7_solver_300` (`300k`)** | **`v4_econ`** | **`A7, max=20, ent=0.55, W=8->32, +solver`** | `63.33%` | **`69.33%`** | **`+6.00pp`** | `7.28->7.50` | **`4.94s`** | `30->20%` |
     | `gate_ibrl_a7_w48_se125_300` (`300k`) | `v4_econ` | `A7, max=20, ent=0.55, W=12->48, se=1.25, +solver` | `63.33%` | `68.00%` | `+4.67pp` | `7.28->7.41` | `6.15s` | `30->25%` |
     | `gate_ibrl_crn_dapo_v1_a7_300` (`300k`) | `crn_dapo_v1` | `A7, max=20, ent=0.55, W=8->32, +solver` | `63.67%` | `67.67%` | `+4.00pp` | `7.27->7.47` | `5.07s` | `30->25%` |
     | `gate_ibrl_a7_h2_300` (`300k`) | `v4_econ` | `A7, max=20, ent=0.55, W=8->32, H=2, round=0` | `65.00%` | `67.00%` | `+2.00pp` | `7.27->7.47` | `11.21s` | `25->30%` |
     - **`H=2` REJECTED** (`11.21s/g`, worse than `H=1`). **`W=48/se=1.25`** slightly over-pruned true winners. **`v4_econ`** beats `crn_dapo_v1` as IBRL base.
     - **CONFIRMED `A5 round=0` on `s400k` (`600g`, `task-11769`):** `56.50% -> 60.17%` (**`+3.67pp`**, `+22` wins, `ante 6.80 -> 7.01`, **`2.79s/g`**).
       - **POOLED `A5 round=0` ACROSS ALL 3 DISJOINT SEEDS (`n=1,500`, `100k+300k+400k`):** **`60.27% -> 64.53%` (`+4.27pp`, `+64` net wins, `z ≈ +3.30σ`, `p < 0.001`!)** at **`2.75–2.79s/g`**! (`A5 round=0` beat `A7 + solver` decisively: `+4.27pp` vs `+1.89pp`.)
     - **HUGE Unactivated Asset Found (`v4_econ/best.pt`):** ALL 7 `OBS=9487` layers (`discard_enc.*`, `pick_pos_gate`, `pick_step_emb`, `big_tag_delta`, `tag_hand_emb`) are still **dead zero (`norm=0.00008–0.0046`, `max=0.00003–0.00022`)**! Directly matches `notes/audits/early_loss_human_audit.txt` (`6/7` early `b_black`/`b_anaglyph` losses from Half Joker + Psychic, debuffed face cards, and 2-card hedging discards vs 5-card flush digs).
     - **Verified `rl_combat_dapo_9487_v1` (`--train-phase combat`, `Macro` frozen at `v4_econ`, `62u / 14.5M` DAPO steps, `crn_nonzero_std_frac=0.81–0.91`, `2h 19m` incl. eval):**
       - **`30,000g` fresh phase-split raw (`seed=300000`):** **`60.38%` `[59.82%..60.93%]`**, `ante=7.03`, `blinds=19.98` (`-0.54pp` vs `v4_econ` `60.92%`). Per-deck: `b_anaglyph +1.80pp`, `b_red +1.55pp`, `b_abandoned +0.80pp`, `b_plasma +0.65pp`, but `b_blue -3.75pp`, `b_zodiac -1.85pp`, `b_black -1.35pp`.
       - `discard_enc.glob_proj` woke `5.7×` (`0.0036 -> 0.0203`), `hand_card_proj` `5.8×`, `big_tag_delta` `3.2×`, **yet still tiny (`max <= 0.001`)**, while `EV` dropped `0.48 -> 0.42` (`anchor_kl=0.019`). Sparse binary `P(win)` RL from `v4_econ` cannot unlock dead-zero `OBS=9487` layers cleanly.
     - **Grand Synthesis (Why Every Fine-Tune of `v4_econ` Stalls at `~60–61%`):**
       - `v4_econ/best.pt` is trapped in a `4.8B`-step local minimum: `SKIP_BLIND = -65` (`row 1 = -0.960`, `NLL = 28.1`), `REROLL_BOSS = -96`, ALL `7` `OBS=9487` layers near-zero (`<= 0.004`), single `512`-d `ro` bottleneck (`AUC_dq = 0.555`), and `40.4%` top-1 agreement with `bc_bu_macro_v2`.
       - **Verified `A5 + --combat-solver` on `s400k` (`600g`, `task-11794`):** `63.00% -> 62.17%` (`-0.83pp`, `2.96s/g`, `ov=477/6,388`) — note parity mismatch (`eval.py` ran `rollout_combat_solver=False` during rollouts while main game used `--combat-solver`). Meanwhile `A5 round=0` across `1,500` disjoint paired games remains **`60.27% -> 64.53%` (`+4.27pp`, `p<0.001`, `2.75s/g`)**.
       - **Recommended Multi-Day Breakthrough Toward `70–75%+` -> `90%+`:** Break out of `v4_econ`'s local minimum via a **fresh `d512 --multi-glob-tokens` (`7` global tokens) student** bootstrapped cleanly from **BOTH `bc_bu_macro_v2` (clean `CASH_OUT`-fixed Human Macro, zero `-65` `SKIP_BLIND` wall!) + `v4_econ` Combat via online DAgger** — mirroring how `distill_d512_dagger_v1` jumped `51.9% -> 61.1%`!

---

### 4.8 Dual-Teacher `d512 --multi-glob-tokens` DAgger Implementation, Compile Speedup & Next-Stage Plan
1. **Replay Cleanup:** Deleted `exit_ibrl_bu2_v1/replay.pt`, `exit_ibrl_bu2_v2/replay.pt`, and `exit_ibrl_bu2_v3/replay.pt` (~`27.6 GB` freed; all `best.pt`/`ckpt.pt` preserved). Older `replay.pt` files (`~59.6 GB` across 10 dirs) remain untouched pending user approval.
2. **Code Changes Implemented & Verified (`ALL PHASE 4 TESTS PASSED!` + real-env GPU runs):**
   - [online_distill.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/online_distill.py): Added `--multi-glob-tokens` (`prefix_tokens=7`), dual-teacher macro mixing (`--macro-teacher-weights`, `--macro-teacher-mix`, `--blind-select-bu-mix`) strictly on `BlindSelect`/`Shop`/`Pack` (keeping `SelectingHand`, `RoundEval`, critic, and aux 100% RL teacher), `aux.forward_all` soft BCE distillation for all 7 `aux_version=2` `ante_surv` heads, `bu_agree` / `skip_p` logging, and `compile_model=cfg.compile_model` on `macro_teacher_net`.
   - [train.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/train.py#L206): Fixed `--frozen-phase-weights` to pass `multi_glob_tokens=None` so checkpoint configs are preserved.
   - [speed.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/models/speed.py#L102-L108): Set `ic.shape_padding = False` and `ic.assume_32bit_indexing = True` inside `configure_compile()`, fixing Inductor `pad_mm.py:292` narrow batch-size range guards that previously triggered `33+` recompiles (`>20 min` stall in update 1) down to `1` recompile (`~3.7–4m` cold compile across all 3 `d512` models).
   - [test_phase4.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/testing/test_phase4.py): Added `test_online_distill_multi_glob_dual_teacher_and_9487_grads` (verifying `kl_rl=0.000` vs `kl_mix=2.812`, `ante_surv` grads, all 7 `OBS=9487` layer grads, and save/reload config).
3. **Measured Smoke & Throughput Benchmarks (RTX 5090, `d512` RL + `bc_bu_macro_v2` + `d512 --multi-glob-tokens`):**
   - Eager `ub=512` (5 updates, `2m24s`): `top1 35.5% -> 48.6%`, `bu 24.9% -> 33.7%`, `skp = 17.11%`, `1,483 sps` (`967 sps` incl. 30g eval). **ALL 7 `OBS=9487` layers woke immediately** (`2.5×–11×` larger than 4.8B-step `v4_econ`: `discard_bias=0.00060`, `glob_proj=0.01996`, `hand_card_proj=0.00822`, `big_tag_delta=0.01146`, `tag_hand_emb=0.00735`, `pick_step_emb=0.04432`, `pick_pos_gate=0.03397`).
   - Compiled `ub=2048` + `shape_padding=False` + `assume_32bit_indexing=True` (`profile_distill.py`):
     - `compile_macro=False`: `roll=6.23s, trn=9.12s -> 2,134 sps`, `peak=12.70 GB`.
     - `macro=False`: `roll=5.38s, trn=6.60s -> 2,734 sps`, `peak=12.97 GB`.
     - **`compile_macro=True`**: `roll=5.28s, trn=6.59s -> 2,761 sps`, `peak=13.93 GB / 32.6 GB` (`0.00s` macro-teacher overhead!).
   - End-to-end compiled `online_distill.py` (`ub=2048`, 3 updates, `p_t: 1.0 -> 0.50`): **`2,087 sps`** in mixed dual-rollout mode (`~8.7h` training + `~0.7h` eval for `65.5M` steps; proportional to `distill_d512_dagger_v1`'s `~5,000 sps` for `61M` vs `140M` total params).
4. **Realistic Post-DAgger Progression (Do NOT Repeat `H=1` ExIt Soft-KL Loop):**
   - Expect pure dual-teacher DAgger (`d512_mgt_dual_v1`) to land near **`~58–61%` raw greedy** on `30,000g` fresh (NOT `64%` yet — `bc_bu_macro_v2` is `9.78%` standalone, so DAgger builds the clean unblocked **`OBS=9487` + `multi_glob_tokens` + open `SKIP_BLIND`** foundation, not free `+3pp` by itself).
   - **Next Step (The Climb Past `61% -> 66–70%+`):** Run **`--crn-dapo --dapo-drop-zero-frac 0.80`** directly from `d512_mgt_dual_v1/best.pt` (NOT `v4_econ`), optionally leveraging `scraped_start_pool/pool_states.jsonl` (`7,908` BU states, `1,023` `b_black`) and hard-deck specialists consolidated via `online_distill.py --teacher-map` (MOPD), plus `IBRL Macro-Vine A5` (`2.75s/g`). Only re-distill into a fresh student if genuinely stronger teachers exist across decks (e.g., `>= +5pp` specialist deltas), NOT from `~2k` `H=1` ExIt overrides (already falsified across 5 runs).

### 4.9 Completed `d512_mgt_dual_v1` (`65.5M` steps, `3,443 sps`) — Structural Gate PASSED, Moving to `rl_mgt_dapo_v1`
- **`30,000g` fresh raw (`best.pt` @ `u=1200`, `39.3M` steps, `seed=300000`):** **`59.09%`** `[58.53%..59.65%]`, `ante=6.969`, `blinds=19.819` (`-1.83pp` vs `v4_econ` `60.92%` — **`97.0%` recovery**, closely mirroring `distill_d512_dagger_v1`'s `97.7%` recovery before RL jumped `+9.2pp`).
  - Note: `best.pt` was selected on a noisy `300g` eval at `u=1200` (`kl=0.024, vmae=0.0135, top1=94.7%`). **`last.pt` (`u=2000`, `65.5M` steps)** tied `61.67%` (`300g`) and improved every distillation metric (`kl=0.014, vmae=0.0090, top1=95.9%, bu=54.3%, pk=82.1%`). On paired `600g` `diagnose_failures`, `last.pt` scored **`61.00%` (`366/600`)** vs `v4_econ/best.pt` `58.83%` (`353/600`).
- **ALL Structural Unblocking Gates PASSED (`tools/d512_mgt_dual_v1_bu_audit.json` vs `v4_econ`):**
  - Overall BU `mean_nll`: **`5.151 -> 1.674` (`3.1×` lower!)**, `top1`: `40.4% -> 42.7%`, `top3`: **`74.7% -> 85.2%` (`+10.4pp`!)**, `mean_ent`: `0.227 -> 0.530`.
  - `SKIP_BLIND`: NLL **`28.125 -> 6.061`**, `top3`: `37.5% -> 81.3%`, `mean_ent`: `1.1e-28 -> 0.161` (live greedy `tag_investment`: `9.8% -> 11.0%`, overall `<1%` greedy because human BU itself only skips `5.88%`!).
  - `REROLL_BOSS`: NLL **`30.000 -> 2.913`**, `mean_prob`: `4.7e-42 -> 8.00%`.
  - `END_SHOP`: `top1` `25.9% -> 34.7%`, `top3` `62.2% -> 79.9%`, `END_SHOP@$25+` `3.76% -> 5.54%`. `REDEEM` `top3`: `45.7% -> 80.3%`. `b_black_ante1_2` `top3`: `81.7% -> 91.3%`.
  - `macro_shop_bias` dead wall erased: **`norm 6.10 (r0=+1.01, r1=-0.96) -> norm 0.29 (r0=+0.047, r1=-0.029)` (`21×` smaller)**.
  - **All 7 `OBS=9487` layers active (`295×–1,832×` larger than `v4_econ`):** `discard_bias=0.1058`, `glob_proj=3.3407`, `hand_card_proj=2.2903`, `big_tag_delta=1.3558`, `tag_hand_emb=0.4716`, `pick_step_emb=2.3000`, `pick_pos_gate=2.3397`.
- **Why `best.pt` lost `-1.83pp` pre-RL:** Almost all extra losses (`+377 / +548`) were **Antes 3–5** (softened mid-game shop entropy `0.227 -> 0.530` from `0.25 * bc_bu_macro_v2`, plus `u=1200` pre-convergence), whereas **Ante 1** was essentially tied (`b_black A1 -10`, `b_anaglyph A1 -17`, `b_abandoned A1 -11`).
- **Next Move (`rl_mgt_dapo_v1`, `40M`-step crisp falsification test from `last.pt`):** Do **NOT** re-run DAgger. Launch `--crn-mode --crn-k 8 --crn-dapo --dapo-drop-zero-frac 0.80 --pool-b-frac 0.15 --macro-temp 1.05 --critic-folds 5 --multi-glob-tokens` from `last.pt` (NO `--unblock-skip-prob` hack needed!) and gate on `30,000g` fresh (`seed=300000`): **promote/scale** if `>= 62.5%` raw (`b_black >= 28%`); **hard-pivot** to hard-deck specialists + MOPD `--teacher-map` + `IBRL Macro-Vine A5` on `mgt_dual_v1` if flat (`<= 61.2%`).

### 4.10 Completed `rl_mgt_dapo_v1` & `rl_mgt_dapo_v2` — Early-Game Tempo Breakthrough, `len_scale` Bug Found, & Falsification Test
1. **Verified `30,000g` Fresh Raw Matrix (`seed=300000`, `±0.55pp` CI):**
   - `v4_econ/best.pt`: **`60.92%`** `[60.36..61.47]`, `ante=7.057`, `blinds=20.069`, `b_black=25.25%` (`Reach A4=83.11%`, `P(win|A4)=73.30%`).
   - `rl_mgt_dapo_v1/best.pt` (`u=150`, `30M`): **`60.49%`** `[59.94..61.05]`, **`ante=7.148`**, **`blinds=20.333`** (all-time highs!), `b_black=24.50%`, `Reach A4=85.48%` (**`-711` A1–A3 deaths!**), `P(win|A4)=70.77%`, `tag_investment=9.5%`.
   - `rl_mgt_dapo_v1/last.pt` (`u=206`, `42M`): **`60.10%`** `[59.55..60.66]`, `ante=7.117`, `blinds=20.192`, **`b_black=28.05%` (`+2.80pp`!)**, `Reach A4=85.17%`, `P(win|A4)=70.57%`, **`tag_investment=16.7%`**, `b_black` A2 hazard **`21.12% -> 16.04%`**.
   - `rl_mgt_dapo_v2/best.pt`: **Bitwise-identical `60.49%` result** (`v2` ran `--critic-warmup-updates 150`, so `u=1..150` had `kl=0.0000` and saved `v1/best.pt` at `u=100`).
2. **Paired `600g` Diagnostic Findings (`diagnose_failures` + `audit_bu_disagreement`):**
   - `dapo_v1/last`: **`62.17%`**, `Copy j_burglar 7.0%->28.6%`, `j_mime 15.0%->36.2%`, `j_mail 1.1%->13.2%`, `j_marble 0%->100%`, **but `$25+` interest fell `46.0%->42.2%`**, `END_SHOP@$25+` fell `5.54%->4.66%`, `Obelisk reset 80.6%`, `Blackboard 72.9%->67.7%`.
   - `dapo_v2/last` (`u=382`, `82.2M`): regressed after warmup — `61.00%` (`600g`), `RustMaskGate lethal 75.3%->70.9%`, `lethal fail 8.1%->9.3%`, `reorders/g 2.96->4.08`, `BU NLL 2.15->2.41`, `Copy j_burglar/mime/mail` collapsed back to `4.9%/11.1%/3.9%`.
3. **Controlled `1,500g` Paired `A1–A3 -> A4–A8` Split Falsification:**
   - `v4_econ (all)`: `62.07%`, `bb=26.0%`, `reachA4=84.27%`, `A1-3=236`, `A4-8=333`, **`A4_$=$30.9`**, **`A6_$=$48.8`**.
   - `dapo_v1/best (all)`: `61.33%`, `bb=29.0%`, `reachA4=86.40%`, `A1-3=204`, `A4-8=376`, `A4_$=$29.4`, `A6_$=$44.7`.
   - `dapo_v1/best A1-3 -> v4_econ A4-8`: **`60.87%`**, `bb=20.0%`, `reachA4=86.27%`, `A1-3=206`, **`A4-8=381`** (even with `v4_econ` taking over and restoring `A6_$=$47.9`!).
   - **Conclusion:** `dapo_v1` did **NOT** just get worse at A4–A8 — it traded **scaling/economy build quality inside A1–A3** for short-term A1–A3 survival tempo.
4. **Two Verified Root Causes in `crn_collector.py`:**
   - [crn_collector.py#L1091-L1093](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/crn_collector.py#L1091-L1093): `len_scale = np.clip(mean_ep_len / max(1.0, float(L)), 0.35, 3.0)` amplifies short A1–A2 losses by **`3.0×`/step** vs **`0.57×–0.85×`/step** on A5–A8 runs (**`5×` gradient skew toward short-term survival** and non-zero-sum CRN weighting).
   - `build_rare_synergy_pool` (`pool_b_frac=0.15`): **100% Ante-1** templates, omitting `b_checkered`, `b_green`, `b_painted`, and `b_zodiac` entirely.
5. **Recommended Next Steps (Strict ROI Order):**
   - **1) `~25 min` paired `600g` `IBRL Macro-Vine A5` (`2.75s/g`) on `rl_mgt_dapo_v1/best.pt` (and optionally `mgt_dual_v1/last.pt`)** — tests whether `multi_glob_tokens` + `BU NLL 2.09` + `reachA4=85.5%` + `bc_bu_macro_v2` clears `v4_econ`'s `64.53%` pooled baseline immediately.
   - **2) Fix `len_scale` (unbiased TD + softened RLOO scaling) & deck coverage in `crn_collector.py`**, and optionally add `start_frac=0.20` from `scraped_start_pool/pool_states.jsonl` (`Antes 1–8` balanced real human builds, NOT 100% Ante-1!).
   - **3) ONE clean bug-fixed `rl_mgt_dapo_v3` from `mgt_dual_v1/last.pt` (NOT `v1/best.pt` and NOT `critic_warmup=150`).** Promote only if `>= 62.5%` raw (`30,000g`); if flat (`<= 61.5%`), officially close pure single-agent on-policy `P(win)` RL and pivot to scalable search-generated data (`50k+` searched games) + bounded `<5s/g` search + architecture/feature upgrades (`d768` / scaling-horizon features / run-conditioned critics).

### 4.11 Verified `+7.50pp` Breakthrough on `dapo_v1/best` (`60.33% -> 67.83%`, `2.89s/g`) & `crn_collector.py` Fixes Applied
1. **`tools/gate_ibrl_dapo_v1_a5_fresh_600.json` (`n=600`, `seed=300000`, PURE MACRO `round=0`, `bc_bu_macro_v2` proposer, `E=5` LCB `beta=0.5`):**
   - Greedy: `60.33%` `[56.37%..64.17%]`, `ante=7.122`, `blinds=20.330`
   - Search: **`67.83%` `[63.99%..71.45%]` (`+7.50pp`, `+45` net wins!)**, **`ante=7.495` (`+0.373`)**, **`blinds=21.145` (`+0.815`)**, `shop=6,681` (`11.1/g`), `overrides=460` (`0.77/g`, `6.9%`), `leth_fix=96`, `skip=1.69%` (`146/8,624`), `rerolls/g=26.75`, **`2.89s/game` total (`2.68s/g` search, `7,828 sps`)**.
   - **Matched `v4_econ`'s `67.83%` peak on `seed=300000` (`n=600`) with `2.25×` the lift (`+7.50pp` vs `+3.33pp`)!**
   - **Pooled across all 4 `IBRL Macro-Vine A5` (`round=0`) benchmarks (`n=2,100`):** **`60.29% -> 65.48%` (`+5.19pp`, `+109` net wins)**.
2. **Step 2 Fixes Applied & Verified in [crn_collector.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/crn_collector.py):**
   - **Fixed `len_scale` (`5×` tempo skew):** Phase-TD (`g_ret - v`) is now unscaled (`1.0×` across all Antes); RLOO uses softly bounded `clip(sqrt(mean_L / L), 0.75, 1.35)` (max ratio `1.8×` instead of `5.2×`).
   - **Fixed Pool B deck coverage:** Added `b_checkered`, `b_green`, `b_painted`, and `b_zodiac` — verified `28` templates covering **`15/15` decks**.
   - **Verified `scraped_start_pool` (`7,908` reconstructed BU states, `reseed=True` hardcoded at `crn_collector.py:551`):** evenly spans Antes 1–8 (`A1:1021, A2:912, A3:1013, A4:1098, A5:1085, A6:1077, A7:1045, A8:657`, `b_black:1023`).
3. **Next Gate (`rl_mgt_dapo_v3`, `40M` steps from `mgt_dual_v1/last.pt`, `critic_warmup_updates=0`, `pool_b_frac=0.05`, `start_frac=0.20` Antes 1–7):** Evaluate `30,000g` fresh raw (`seed=300000`) + `600g` `IBRL Macro-Vine A5`. Promote if **`>= 62.5%` raw** (or **`>= 70%` search**); otherwise close pure on-policy `P(win)` RL and pivot to scalable search data + bounded `<5s/g` search + architecture/feature scaling.

---

### 4.12 Completed `rl_mgt_dapo_v3` — Pure Single-Agent `P(win)` RL Formally CLOSED; Audited Top-3 Roadmap Activated

1. **Verified `rl_mgt_dapo_v3/best.pt` (`61.15M` steps, `306` updates, fixed `len_scale`, `start_frac=0.20` A1–A7, `critic_warmup=0`):**
   - **`30,000g` fresh raw (`seed=300000`, [rl_mgt_dapo_v3_best_raw_30000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/rl_mgt_dapo_v3_best_raw_30000.json)):** **`60.56%`** `[60.01%..61.11%]`, `ante=7.058`, `blinds=20.020`, `b_black=24.55%`, `Reach A4=83.38%`, `P(win|A4)=72.63%`.
   - **BU Val Audit ([rl_mgt_dapo_v3_bu_audit.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/rl_mgt_dapo_v3_bu_audit.json)):** `nll=2.130`, `top1=43.03%`, `top3=82.99%`, `END_SHOP@$25+=4.59%` (vs `11.03%` BU), `Reroll=13.40%` (vs `23.11%` BU), `tag_investment=16.67%` (vs `40.48%` BU).
   - **Paired `600g` `IBRL Macro-Vine A5` (`seed=300000`, [gate_ibrl_dapo_v3_a5_fresh_600.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/gate_ibrl_dapo_v3_a5_fresh_600.json)):** `62.50% -> 64.67%` (`+2.17pp`, `ante 7.217 -> 7.45`, **`2.53s/g`**).
2. **VERDICT — Pure Single-Agent On-Policy `P(win)` RL Is Formally CLOSED:**
   - Across `~15` runs (`e1` -> `e2a_v2` -> `rl_mgt_dapo_v1..v3`), 300-step sparse binary `P(win)` RL hits a hard credit-assignment wall at **`~60–61%` raw greedy** (`a_rloo` noise `std ~ 0.45`, critic `bu_pool_b RMSE=0.198`, `vf+aux` dominating `BatchedMuon`). Do **NOT** launch further pure on-policy PPO/CRN-DAPO runs across all 15 decks.
3. **Audited Top-3 Roadmap (Goal: Validated `+5pp+` Raw Greedy Trajectory -> `70–75%+` -> `90%+` Gold Stake WR):**
   - **Priority #1 — Hybrid Search (`IBRL Macro-Vine A1–A8` with `H=0` full rollouts on `A7–A8` + Selectively Gated `CombatVine`):** **✅ PASSED (`tools/gate_hybrid_search_dapo_v1_300.json`, `300g` paired `seed=300000`):**
     - Greedy (`rl_mgt_dapo_v1/best.pt`): `64.33%` `[58.76%..69.54%]`, `ante=7.38`, `blinds=21.04`, `b_black=15.0%`.
     - **Hybrid Search (base critic):** **`70.67%` `[65.28%..75.53%]` (`+6.34pp`)**, `ante=7.77`, `blinds=22.00`, `b_black=35.0%` (`+20.0pp`), `6.06s/g` (`3,479 sps`).
     - **Hybrid Search + `blend50_base_v3` (`tools/gate_hybrid_search_dapo_v1_blend50v3_300.json`):** **`71.67%` `[66.32%..76.47%]` (`+7.34pp` vs Greedy! NEW ALL-TIME RECORD!)**, **`ante=7.83` (`+0.45`)**, **`blinds=22.16` (`+1.12`)**, **`b_black=40.0%` (`+25.0pp`!)**, **`3.38s/g` (`3.12s/g` search, `6,227 sps`!)**, `shop=3,461`, `combat_vine=980` (`122` ov), `total_ov=367`, `skip=1.7%`. (`b_yellow=90%, b_blue=85%, b_magic=85%, b_red=80%, b_ghost=80%, b_zodiac=80%, b_green=75%, b_painted=75%, b_abandoned=70%, b_checkered=70%, b_nebula=65%, b_anaglyph=65%, b_plasma=60%, b_erratic=55%`.)
   - **Priority #2 — Detached Calibrated 5-Head Critic (`critic.py` leak fix + BU Reanalyze + StED) + Decoupled Scaled Playout-Cap Completed-Q ExIt:**
     - **2A (`✅ PASSED`, `critic_detached_v3` + `blend50_base_v3`):** Standalone 5-head LayerNorm+SiLU+Dropout HL-Gauss on `ro.detach()` + `178`-d raw macro context (`tools/train_detached_critic.py`), trained with strict held-out OOF (`fold e == seed % E`) on `2,500` BU states × `K=16` CRN + `2,400` MC games + `415` decisive StED pairs (`brier=0.1051`, zero overfitting). Paired 200-state × `M=16` CRN benchmark: `base_main RMSE=0.1227 (on=0.1119, off=0.1281, bu=0.1371, pair=90.6%)`, `base_oof RMSE=0.1204`, `v3_lcb RMSE=0.1201 (off=0.1024)`, **`blend50_base_v3 RMSE=0.1119 (R²=0.8267, on=0.0903, off=0.1035, bu=0.1518, pair=90.6%)`** -> lifted Hybrid Search **`+1.00pp` (`70.67% -> 71.67%`, `b_black 35% -> 40%`)**!
     - **2B (`decoupled_macro_g1`, ❌ FLAT — Macro-Only ExIt Fine-Tuning Closed):** `4c × 1,000g` (`5h17m`, `37,156` clean `W=8->32` `blend50_base_v3` full-search roots, `~2,504` overrides, `0%` Combat drift, `0%` override oversampling, `value/aux/pick=0`, `sted=0.25`, `ema=0.995`): `30,000g` fresh (`seed=300000`) split-phase greedy = **`60.18%` (`best.pt`, `ante=7.13`, `b_black=24.70%`) / `60.38%` (`ckpt.pt`, `ante=7.11`, `b_black=25.05%`)** vs `60.49%` baseline (`anchor_kl` collapsed `0.000217 -> 0.000029`, `policy_kl` frozen `0.0114 -> 0.0107`). All 6 Macro-only ExIt fine-tunes on `v4_econ`/`dapo_v1` stall at `~60.5%` greedy.
     - **Pivot Active — Track 1 (Hard-Deck Stake 4->8 JSRL Specialists + MOPD `--teacher-map`) & Track 2 (Decoupled `CombatVine` Distillation):** 5 weakest decks (`b_black 25%, b_anaglyph 49%, b_nebula 50%, b_plasma 55%, b_erratic 55%`) avg `46.8%` vs `67.4%` on the other 10 decks (`+15pp` on those 5 = **`+5.0pp` overall greedy WR**).
       - **Track 1 (`spec_bblack_jsrl_v1`, ❌ FLAT — Pure-RL JSRL Specialist Closed):** `30M` steps (`4h15m`), Stake 4->8, fixed `vf_coef=0.167`, NO `share_ctl`, new `eps=1e-8` emb Adam: `3,000g` fresh `b_black` (`seed=300000`) = **`28.13%` (`best.pt`, `ante=4.70`) / `26.73%` (`last.pt`, `ante=4.60`)** vs `28.05%` baseline (`+0.08pp`). **`46.0%` of all `b_black` runs die in Antes 1–3** (`A1=639, A2=427, A3=315`).
       - **Track 2 (`combat_vine_v1`, killed at `52.6%` @ `n=28,229` -> Option C Fix):** `1,920` `K=16` probes ran in **`7.5m` (`~15,000` probes/hr!)** with **`17.5%` SE-confirmed override rate**, but `anch_kl` blew up to **`0.577`** (zero lethal / A5–8 states in replay). Pivoting to **Option C**: zero-init **`PickLoop`** (`pick_pair_exact` 8-feature combinatorial residual + `pick_set_attn` over chosen cards) in [policy.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/models/policy.py) + anchor-protected `anchor_ring` (all A1–8 + lethal) in [train_combat_vine.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/train_combat_vine.py).
     - **2B:** Decouple `43M` Macro and frozen `43M` Combat (`0.000%` Combat drift, drop LoRA), collect Playout-Cap (`p=0.25`) Hybrid Search games with **Gumbel Completed-Q KL targets** and **ZERO override oversampling (`override_frac=0.0`, `value_weight=0.0`, `aux_coef=0.0`, `pick_weight=0.0`)**.
       - **Short Validation Gate (`30,000g` fresh split-phase greedy, `seed=300000`):** Gen 1 (`4k` games) `>= 62.5%` (`>= +2.0pp` over `60.49%`), Gen 2 `>= 64.5–66.0%+` monotonic compounding.
   - **Priority #3 (If needed for Combat / `b_black` / `75% -> 90%+`):**
     - **3A:** Decoupled `CombatVine` distillation (and attention-pooled Direct Factored Set-Scorer + exact Rust per-arm consequence features if autoregressive misses persist).
     - **3B:** Same-origin hard-deck specialists (`b_black`, `b_nebula`, `b_anaglyph`, `b_plasma`) via Stake 1->8 JSRL + random joker bans + DAPO, consolidated via `online_distill.py --teacher-map` (MOPD).
4. **Explicitly Rejected Dead Ends (Do NOT Retry):** Pure single-agent sparse `P(win)` PPO/CRN-DAPO on 15 decks, `tools/train_ibrl_gate.py` MLP on `ro`, `d768` scaling before fixing credit assignment, `MacroLoRA`/`DPO` on `<2k` pairs, `ex_it.py` override oversampling (`override_frac > 0`), naive mean-pool `DirectCombatSetScorer` (`combat_p2_v2`), `H=2` Macro-Vine (`11.21s/g`), global `--full-combat`.
5. **External Ablations Synthesis ([external_antezero_arch_ablations.md](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/notes/research/external_antezero_arch_ablations.md), antezero runs through `136e`):**
   - **Validates our current strategy:** Confirms the bottleneck has shifted from trunk width/micro-architecture to **exploration/strategy diversity** (`d384 L8` = `52.9%` vs `d512 L12` = `53.5%` at u20k; generic tweaks like `rmsnorm`, `swiglu`, `qknorm`, `periodic`, `pair_bias`, `val_res`, `policy_mlp`, `TokenMoE`, `readout_tokens`, and `critic_separate` were all neutral/negative in RL).
   - **Adopted now (`0%` sps cost):** Dedicated `eps=1e-8`, `wd=0.0` Adam optimizer group for embeddings in [optim.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/models/optim.py) (fixes ~30× slower embedding drift caused by shared `eps=1e-5`, `+1.58 pts` in `127a` vs `125a`).
   - **Queued for Priority #3 / future fresh students (high-leverage Balatro inductive biases):** (a) zero-init `PickLoop` upgrades (`pick_pair_exact` + incremental lookahead + `pick_set_attn` + `pick_init_fix`, **`+3.16–3.95 pts` & `2.31×` faster**), (b) `joker_filters` (`TRIGGER_JOKER_i` masked AND actions, **`+2.99 pts`**, cleanest path to removing hardcoded solver overrides), and (c) `ent_enc=rolemat` (`ent_role_fix=1`, `delta_wd=0`, **`+3.30 pts`**).
   - **Avoid:** `share_ctl` with HL-Gauss (`-2.06 pts` in `109b`), PopArt (`-0.3 pts`), extra value epochs (`-3.8 pts`), entity ID dropout in PPO (`-1.36 to -2.33 pts`), and width-only scaling without depth (`d256 L6` vs `d192 L6`).

---

### 4.13 Completed Structural Fixes (`emb_fix=1`, `PickLoop v3`, `search.py:3518`), Falsifications & Path Forward

1. **Code & Architecture Upgrades Landed (verified via `testing/test_phase4.py` -> `ALL PHASE 4 TESTS PASSED!`):**
   - **Complete zero-init `PickLoop v3`** ([policy.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/models/policy.py), [io.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/models/io.py)): `pick_pair_exact` (8 combinatorial features) + `pick_set_attn` + `pick_lookahead` (exact vectorized `chosen | {j}` hand type, upgrade sign fixed to `ht_j < ht_cur` since `FlushFive=0..HighCard=11`) + `pick_chosen_emb` + `pick_step_key`, plus `set_invariant` passthrough in `Policy.evaluate_actions`.
   - **`emb_fix=1`** ([policy.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/models/policy.py), [io.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/models/io.py), [online_distill.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/online_distill.py) `--emb-fix`): fixes verified `27×` embedding scale pathology (`std=1.0 -> 0.02`, skipping zero-init tables & `hand_emb` in `copy_text_embeddings`); [optim.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/models/optim.py) now routes **all** `nn.Embedding` weights to `Adam(eps=1e-8, wd=0.0)`.
   - **Dead-code bugfix in [search.py#L3518](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/search.py#L3518):** `_finalize_macro_vine_job` now passes `chosen_action` / `greedy_action` to `_build_completed_q_policy` (fixing `decoupled_macro_g1`'s frozen `top1_agree=97.4%` / `anchor_kl=0.000029`).

2. **Verified Experimental Outcomes (`seed=300000` Gold Stake S8):**
   - **`combat_vine_pickloop_v2`** (unbounded NLL, `set_invariant=False`): **`58.47%`** (`1,500g`, `ante=7.002`, `b_black=28.0%`, `anch_kl` hit `0.0836`, `ent` blew up `0.633 -> 0.935`).
   - **`combat_vine_pickloop_v3`** (anchored pairwise DPO, `set_invariant=True`, `PickLoop v3`): **`58.87%`** (`1,500g`, `ante=7.081`, `b_black=21.0%`, `dpo_acc=94.2%–98.5%` memorizing `350` overrides, `anch_kl=0.0345`).
   - **`gate_1step_vblend50.py`** (`300g` paired, zero-peek `OPEN_` fixed after catching initial `+6.33pp` pack-peek bug): **`60.33% -> 60.67%` (`+0.33pp`)** (`ante 6.49 -> 6.58`, `b_black 20% -> 30%`, `1.24s/g`). Cleanly falsified 1-step `V_blend50` Dense-GAE Actor-Only RL (Option C1).
   - **`gate_fast_macro_w4_16_300`** (`300g` paired, `W=4->16`, `round=0`): **`64.33% -> 67.67%` (`+3.34pp`)**, `ante 7.38 -> 7.53`, `2.94s/g`.
   - **`decoupled_macro_g2`** (`2c × 900g`, `W=6->24`, `search.py:3518` fixed, `ema=0.0`): overshot (`top1_agree=71%–77%` because `ex_it.py:236` scales macro anchor by `0.15`) and rolled back on both cycles (`ckpt.pt` = `dapo_v1/best.pt`, establishing exact `1,500g` `seed=300000` baseline = **`62.00%`**, `ante=7.19`, `b_black=18.0%`).
   - **Offline sweep on saved `250k` `decoupled_macro_g2` replay (`1,256` top-1-promoted overrides):**
     - `decoupled_macro_g2_offA` (`ov_frac=0.05, anchor_kl=1.0, lr=6e-6, 60 steps`, `11.6s` train): **`62.60%`** (`1,500g`, `b_black 18% -> 34%`) and **`61.24%` `[59.88%..62.58%]` on `5,000g` fresh** (`+0.75pp` vs `60.49%` 30k mean, `b_black=27.84% [+3.34pp]`, `b_ghost +5.4pp`, `b_checkered +4.2pp`, `b_zodiac +4.0pp`, `b_anaglyph +2.8pp`, `b_plasma +1.8pp`; below strict `61.50%` gate).
     - `decoupled_macro_g2_offB` (`ov_frac=0.0, anchor_kl=0.50, lr=8e-6, 80 steps`): `60.73%` (`1,500g`, `b_black=28.0%`).
   - **Fresh student `d512_embfix_pickv3_v1`** (`u=600`, `19.66M` steps, `emb_fix=1` + `PickLoop v3` + `multi_glob_tokens`): crushed `distill_d512_mgt_dual_v1` at matched `u=600` (`policy_kl 0.0479 -> 0.0285 [-40.5%]`, `gate_kl -53%`, `val_kl -64%`, `val_mae 0.0221 -> 0.0156 [-30%]`, `top1 92.88% -> 94.24%`, `bu_agree 54.52% -> 56.86%`, `pick_acc 80.13% -> 80.82%`, `eval_1500g=58.73%`, `ante=7.03`, `b_black=22.0%`).
   - **Post-DAgger RL `rl_embfix_pickv3_v2`** (`37.11M` steps, `3h47m`, `num_envs=512`, `~2,900 sps`, `22/30 GiB` RAM, `vf_coef=0.167`, NO `share_ctl`, `start_frac=0.20`; note `num_envs=1024` hit `29.6/30 GiB` swap thrashing and was cancelled): **`best.pt=59.27%` (`b_black=27.0% [+5pp]`), `ckpt.pt=58.73%` (`b_black=26.0%`)** on `1,500g` fresh (`win_fresh` climbed `20.7% -> 50.5% @ u187 -> 48.1%`).

3. **Honest Structural Diagnosis & Next Two Concrete Paths Toward `70–75%+ -> 90%+`:**
   - **Why no `<= 90m` run cleared `+5pp` greedy:** (a) Pure sparse binary `0/1` RL hits a credit-assignment ceiling around `~60–61%` across all ~16 runs; (b) `<= 90m` search distillation only produces `~350–1,256` overrides — **`20×–50×` too small** to generalize in `9,487`-d obs space (causing either paralysis or small-N DPO overfitting); and (c) 1-step `V_blend50` fails (`+0.33pp` zero-peek), so multi-step CRN search (`71.67%`, `+7.34pp`, `b_black=40%`, `3.38s/g`) remains the only verified strong improvement operator.
   - **Path 1 (Multi-Day High-Volume Hybrid Search ExIt, Ready Now):** Resumable `30k–50k`-game Hybrid Search ExIt with fixed `search.py:3518`, `ov_frac=0.05`, `distill_anchor_kl=1.0`, `lr=6e-6`, `ema_decay=0.0`, and periodic `critic_detached` refits, transferring the `+7.34pp` Hybrid Search edge into `emb_fix=1 + PickLoop v3` across large override volume (`~25k–40k` overrides).
   - **Path 2 (Multi-Day Architecture + Curriculum Build):** Add remaining `external_antezero_arch_ablations.md` inductive biases — `ent_enc=rolemat` (`+3.30 pts`, ~1–2 days) + `joker_filters` (`+2.99 pts`, ~2–3 days) + `text_embeddings_512_v2.pt` — plus full `u=2000` DAgger bootstrap and multi-reward curriculum annealing (`best_score` / `deckfix` / `0/1 win` multi-head HL-Gauss).

---

### 4.14 ExIt Distillation Closed on `dapo_v1`; Unshackled Compiled PPO Breakthrough (`b_black +7.33pp`) & Path C MOPD Roadmap

1. **Same-Origin Baseline (`training/weights/rl_mgt_dapo_v1/best.pt`, `30,000g` fresh `seed=300000` raw, [rl_mgt_dapo_v1_best_raw_30000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/rl_mgt_dapo_v1_best_raw_30000.json)):**
   - Overall: **`60.49%`** `[59.94%..61.05%]`, `ante=7.148`, `blinds=20.333` (`2,000g` per deck).
   - 5 lagging decks: `b_black 24.50%`, `b_anaglyph 49.45%`, `b_nebula 50.00%`, `b_plasma 53.55%`, `b_erratic 53.80%` (other 10 decks range `60.60%`–`80.15%`).

2. **Formal Closure of ExIt / Completed-Q / CombatVine Distillation on `dapo_v1`:**
   - **`hybrid_shards_g1` (`6,000g` Hybrid Search, `seed=400000..405999`, `4h 48m`, `2.93s/g`):** True 6,000g Search WR = **`64.97%`** (`3,898/6,000`, `ante=7.492`, `b_black=34.83% [+10.33pp]`, `skip=1.60%`).
   - **Gen 1 Distillation (`5,000g` fresh `seed=300000`):** `macro_only=60.36%` (`b_black=25.45%`), `combat_only=60.08%` (`b_black=24.25%`), `combined=61.28%` `[59.92%..62.62%]` (`ante=7.185`, `b_black=25.45%`, `A1-3=706`).
   - **`gen1_fix_combined` (override-anchor cancellation fixed; `val_ov_acc` `4.0% -> 14.5%` macro / `19.3%` combat):** **`59.70%` `[58.33%..61.05%]`** (`ante=7.02`, `b_black=27.25%`, **`A1-3=831 [+125 deaths]`**). **Verdict: ExIt distillation on `dapo_v1` is formally CLOSED — do NOT retry.**

3. **BREAKTHROUGH — Unshackled Compiled Standard PPO on `b_black` (`+7.33pp`, `>5σ`, Still Rising!):**
   - Root cause of earlier 16-run `~60–61%` plateau: `anchor_kl` shackling back to `dapo_v1`/`v4_econ`, `crn_mode=True` RAM starvation (`E=512, ub=512`), `critic_folds=5` bypassing `torch.compile`, `share_ctl`/high-`vf` trunk interference, and only `~5M–15M` steps per deck across 15 decks.
   - **Config:** `crn_mode=False`, `--compile`, `anchor_kl_coef=0.0`, `critic_folds=0`, `vf_coef=0.166667`, NO `--share-ctl`, `E=1024, T=64, ub=2048`, `PickLoop v3` migrated, same-origin from `rl_mgt_dapo_v1/best.pt`, `~4,500–4,620 sps` steady-state (`7,544 sps` critic warmup).
   - **Stage 1A (`rl_spec_bblack_fast_s1a`, `35.06M` steps, `2h 23m`, `--stake-only 0`, `lr=2e-5->8e-6`, `ent=0.002`):** In-loop 300g Gold `eval_g` climbed `25.33% -> 28.33%` (`kl=0.0009, ent=0.427, EV=0.893`).
   - **Stage 1B (`rl_spec_bblack_fast_s1b`, `35.0M` steps, `2h 25m`, `--stake-only 8`, `lr=1.5e-5->3e-6`, `ent=0.001`):** `kl=0.0004–0.0007, ent=0.37, EV=0.88–0.90`.
   - **Verified `3,000g` Fresh `b_black` Gold Stake (`seed=300000`, raw greedy):**
     - Baseline `rl_mgt_dapo_v1/best.pt` (`2,000g` slice): `24.50%` (`ante=4.616`)
     - `best.pt`: **`30.17%`** `[28.55%..31.83%]` (`ante=4.811`, `blinds=13.084`)
     - **`ckpt.pt` (`last`, `upd 535`, [spec_bblack_fast_s1b_last_3000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/spec_bblack_fast_s1b_last_3000.json)): `31.83%`** `[30.19%..33.52%]` (**`+7.33pp`, `955/3,000`**, `ante=4.966`, `blinds=13.323`, still rising at `upd 535`!)

4. **Active Roadmap — Path C Gate Tripped -> Pivoted to Path A (`64cde8f` `PickLoop` Speedups + `ent_enc=rolemat` + MOPD+DAgger):**
   - **Completed Gate (`spec_bnebula_fast_g8`, `35M` steps pure Gold Stake, `2h 22m`, `~4,733 sps`, from `rl_mgt_dapo_v1/best.pt`):**
     - Baseline `rl_mgt_dapo_v1/best.pt` (`2,000g` slice): `50.00%` (`ante=6.529`, `blinds=18.567`).
     - `best.pt` (`u300`, `3,000g` fresh `seed=300000`): **`51.00%`** `[49.21%..52.79%]` (`ante=6.359`, `blinds=18.034`, `1,530/3,000`).
     - `ckpt.pt` (`last`, `u535`, `3,000g` fresh `seed=300000`, [spec_bnebula_fast_g8_last_3000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/spec_bnebula_fast_g8_last_3000.json)): **`52.07%`** `[50.28%..53.85%]` (**`+2.07pp`**, `ante=6.521 [-0.008]`, `blinds=18.349`, `1,562/3,000`, `A1-3: 775 -> 694 [-81 deaths]`).
     - In-loop 300g `eval_g`: `50.0% (u50) -> 55.67% (u300) -> 54.33% (u535)`; `win_fresh`: `42.35% -> 50.15%`, `win_pool`: `63.55% -> 68.55%`, `EV=0.868, kl=0.0007, ent=0.388`.
     - **VERDICT — Kill Gate Tripped (`+2.07pp < +5pp` in `35M` steps):** Per plan, pivoting now to **Path A** (`64cde8f` exact algebraic `PickLoop v3` speedups + `ent_enc=rolemat` with `ent_role_fix=1`, `ent_delta_wd=0` -> fresh `emb_fix=1` student via MOPD+DAgger -> long unshackled compiled PPO) before training additional specialists.
   - **Path A Code & Stage A Completed (`64cde8f` + `ent_enc=rolemat` + `distill_d512_rolemat_v1`):**
     - **`64cde8f` exact algebraic `PickLoop v3` speedups ([policy.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/models/policy.py)):** Factored `bmm` card logits, `<=4`-slot `set_attn`, and incremental running accumulators over the 4 picked cards. Verified `pk_match=True`, `lp_max_diff=9.54e-07`, `ent_max_diff=2.38e-07`. `d512` compiled PPO throughput jumped **`4,733 -> 6,970 sps` (`+47.3%`!)** at `ub=2048` (`collect=3.65s`, `update=5.75s`, `9.40s/upd`).
     - **`ent_enc=rolemat` (`ent_role_fix=1`, `ent_delta_wd=0`, [entity_encoder.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/models/entity_encoder.py)):** Declarative specs for 100% of `ids.json` (150 jokers, 22 tarots, 12 planets, 18 spectrals, 32 vouchers, 32 packs, 8 enhancements, 5 editions, 16 decks); `delta_id`, `role_mat`, and all concept embeddings routed to `Adam(eps=1e-8, wd=0.0)`. All Phase 4 tests passed.
     - **Stage A `distill_d512_rolemat_v1` (`u=1500`, `49.15M` steps, `5h 16m`, teachers: `dapo_v1` + `b_black:spec_bblack_fast_s1b/ckpt.pt`):** Tightest distillation yet (`policy_kl=0.0161`, `top1=96.4%`, `val_mae=0.0100`, `pick_acc=79.0%–80.8%`). Verified `5,000g` fresh (`seed=300000`) raw greedy: **`last.pt = 59.82%`** `[58.45%..61.17%]` (`ante=7.110`, `blinds=20.162`, `b_black=25.45%`, `b_plasma=56.76%`, `b_erratic=56.16%`) / `best.pt (u=900) = 59.74%` (`b_black=26.65% [+2.15pp]`).
     - **COMPLETED — Stage B `rl_d512_rolemat_v1` (`250.02M` steps, `3,815` updates, `13h 38m`, `~5,658–5,918 sps`, exit code 0) — ✅ `+5.85pp` BREAKTHROUGH (`>15σ`, ALL `15/15` DECKS UP!):**
       - **Verified `30,000g` fresh Gold Stake S8 raw greedy (`seed=300000`, zero search, zero solver):**
         - `best.pt` (`u=3750`, [rl_d512_rolemat_v1_best_30000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/rl_d512_rolemat_v1_best_30000.json)): **`66.00%`** `[65.46%..66.53%]`, `ante=7.308`, `blinds=20.149` (`19,799/30,000`).
         - **`ckpt.pt` (`last`, `u=3815`, [rl_d512_rolemat_v1_last_30000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/rl_d512_rolemat_v1_last_30000.json)): `66.34%`** `[65.81%..66.88%]`, `ante=7.355`, `blinds=20.260` (**`19,903/30,000`, `+1,755` net wins vs `rl_mgt_dapo_v1/best.pt` `60.49%`!**).
       - **Per-deck `2,000g` deltas (`rl_mgt_dapo_v1/best.pt -> rl_d512_rolemat_v1/ckpt.pt`):** `b_black 24.50% -> 35.65% (+11.15pp)`, `b_anaglyph 49.45% -> 58.20% (+8.75pp)`, `b_magic 63.65% -> 71.95% (+8.30pp)`, `b_erratic 53.80% -> 61.95% (+8.15pp)`, `b_zodiac 67.50% -> 74.55% (+7.05pp)`, `b_red 63.55% -> 70.15% (+6.60pp)`, `b_abandoned 60.60% -> 66.95% (+6.35pp)`, `b_checkered 63.15% -> 68.75% (+5.60pp)`, `b_nebula 50.00% -> 55.45% (+5.45pp)`, `b_plasma 53.55% -> 58.80% (+5.25pp)`, `b_ghost 68.75% -> 74.00% (+5.25pp)`, `b_green 65.05% -> 69.55% (+4.50pp)`, `b_painted 64.00% -> 66.80% (+2.80pp)`, `b_blue 79.70% -> 81.85% (+2.15pp)`, `b_yellow 80.15% -> 80.55% (+0.40pp)`.
       - **Still rising at `u=3815`:** `eval_sampled` (`450g`) climbed `54.44% (u250) -> 63.11% (u1750) -> 68.89% (u3500) -> 68.22% (u3815)` (now **above** greedy!), `win_fresh` `51.45% -> 58.50%` (peak `61.30%` @ `u3500`), `kl=0.00109`, `ent=0.479`, `EV~0.88`, `skip_rate~4.2%`.
       - **Next Scale-Up:** Resume `rl_d512_rolemat_v1` to `1B–1.5B` total steps (annealing `ent_coef` `0.0015 -> 0.0005`, `lr` `5e-6 -> 2e-6` once plateaued, `start_frac=0.0`), plus future `joker_filters` (`TRIGGER_JOKER_i`, `+2.99 pts`) and optional bounded `<5s/g` search for `75% -> 90%+`.

---

### 4.15 Matched `critic_detached_rolemat_v1` + Hybrid Search BREAKTHROUGH (`74.30%` @ `3.31s/g`) & `T=64` Drift Forensic Audit

1. **New All-Time `30,000g` Fresh Raw Greedy Best:**
   - `training/weights/rl_d512_rolemat_jf_s2/ckpt.pt` (`u=535`, `--joker-filters`, anchored): **`66.89%` `[66.36%..67.42%]`** (`ante=7.304`, `blinds=20.02`, `b_black=33.15%`, [jf_s2_winner_fresh_30000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/jf_s2_winner_fresh_30000.json)). Note: `A7–8` losses fell `-31.4%` (`1,474 -> 1,011`), while `A1–4` losses rose `+443` (`5,562 -> 6,005`).

2. **ALL-TIME RECORD — Matched `critic_detached_rolemat_v1` + Zero-Peek Hybrid Search (`74.30%`, `3.31s/game`):**
   - Wired `joker_filters` consistently into `tools/train_detached_critic.py`, `tools/bench_critic_mc.py`, and `training/reinforcement/search.py` (`ALL PHASE 4 TESTS PASSED!`).
   - **`critic_detached_rolemat_v1` (`34m 50s`, `2,500` BU × `K=16` CRN + `2,400` MC games + `600` StED pairs, `ep=4` saved + `cache.pt`):** 200-state CRN benchmark ([bench_critic_rolemat_v1.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/bench_critic_rolemat_v1.json)): **`RMSE=0.1299`, `R^2=0.7672`, `MAE=0.0983`, `on_policy=0.1173`, `off_policy=0.1248`, `bu_pool_b=0.1562 (bias=+0.004)`, `pairwise_acc=80.0%` (`LCB=80.0%`)**.
   - **`300g` paired gate ([gate_hybrid_rolemat_jf_s2_300.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/gate_hybrid_rolemat_jf_s2_300.json), `seed=300000`):** Greedy `69.33%` -> Search **`75.00%` `[69.80%..79.56%]` (`+5.67pp`)**, `ante=7.88`, `blinds=21.66`, **`3.74s/g`**.
   - **`1,000g` paired confirmation ([gate_hybrid_rolemat_jf_s2_1000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/gate_hybrid_rolemat_jf_s2_1000.json), `seed=300000`):** Greedy `67.80%` (`ante=7.37`, `blinds=20.20`) -> **Hybrid Search (`IBRL Macro-Vine A1–A8`, `full_ante=7`, + `CombatVine` + `blend50 LCB 0.5`): `74.30%` `[71.50%..76.91%]` (`+6.50pp` paired, `+7.41pp` vs 30k baseline!)**, **`ante=7.85`**, **`blinds=21.55`**, **`3.31s/g` (`3.06s/g` search, `7,589 sps`)**, `shop=11,519`, `round=4,145`, `overrides=2,481`, `leth_fix=1,281`, `gen_play_miss=2`, `skip=3.9%`, `rerolls/g=26.4`.
   - **Per-deck `1,000g` Search (`12/15` decks improved, `6` decks `82%–90%`):** `b_blue 89.55%`, `b_abandoned 88.06% (+17.9pp)`, `b_zodiac 87.88% (+13.6pp)`, `b_yellow 85.07%`, `b_ghost 83.58% (+14.9pp)`, `b_magic 82.09% (+6.0pp)`, `b_green 76.12%`, `b_painted 75.76%`, `b_checkered 73.13%`, `b_red 71.64%`, `b_erratic 71.21% (+7.6pp)`, `b_nebula 68.66% (+16.4pp)`, `b_anaglyph 63.64% (-3.0pp)`, `b_plasma 54.55% (+10.6pp)`, `b_black 43.28% (+3.0pp vs 40.3%, +10.1pp vs 33.15% 30k)`.

3. **Forensic Audit of the `~66.9%` `T=64` PPO Degradation Wall (All Causes Verified):**
   - **Closed trials:** `spec_rolemat_black_v1` (killed `u=668`, `3,000g` `best.pt=34.43%` `[32.75%..36.15%]` vs `33.15%` base, `b_black` pool won `54%` vs `31%` fresh); `d512_rolemat_v3_scale` (killed `u=668`, exposed raw-logit entropy bypass bug in `policy.py:756` — fixed to `F.log_softmax(lp_all.masked_fill(~m_non_ro, -1e9), dim=-1)`); `d512_rolemat_v3_clean` (killed `u=648`, `eval_greedy 64.89% -> 62.22%`, `win_fresh 59.7% -> 55.5%` while `win_pool` stayed `64.8%`).
   - **`--async-collect` (`DoubleBufferedRolloutCollector`) verified 100% bug-free** (sync `v1c` collapsed `-12.2pp` identically).
   - **True root causes:** (a) **`T=64` truncation drift**: average run is `~275` steps, so `T=64` covers only `23%` (`55.5%` bootstrap weight on `V(s_T)`), causing `reward_blind=0` PPO to Goodhart `V(s_T)` and erode Ante 1–4 fresh-run play (`v1c` crashed `-12.2pp` at the exact update `anchor_kl` hit `0`); (b) **`start_share=0.50` logging artifact** (`deque(maxlen=2000)` saturates for any `start_frac > 0`): `v1` ran `0.20->0.0` and `v2_pool`/`jf_s2` ran `0.15`, whereas `v3_clean` accidentally ran `0.50` (`62.7%` Ante 4–8 pre-built BU boards!).
   - **Completed & Closed (Rank #2): `d512_rolemat_t256_v1`** (`T=256, num_envs=256, gae_lambda=0.99`, `48M` steps, `u=733`, `4h 9m`, no async-collect):
     - **`best.pt` (`30,000g` fresh `seed=300000`, [rolemat_t256_v1_best_30000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/rolemat_t256_v1_best_30000.json)):** **`66.36%` `[65.82%..66.89%]`**, `ante=7.2825`, `blinds=19.881`, `b_black=32.30%` (**`-0.53pp`** vs `jf_s2/ckpt.pt` `66.89%`; `9/15` decks down; `Loss A1–8: 1572,1452,1439,1618,1697,1189,577,548`, `sum=10,092`, `+160` net losses).
     - **`ckpt.pt` (`u=733`, stopped at `12,820/30,000`):** **`62.5%` `[61.66%..63.34%]`** (`-4.4pp`, `~10σ` below `jf_s2/ckpt.pt`!). In-loop 450g evals confirmed downward drift (`u200: 66.67%, u400: 67.33%, u600: 64.89%, u733: 62.89%`).
     - **VERDICT — Pure On-Policy `0/1` PPO Fine-Tuning from `jf_s2` Is FORMALLY CLOSED:** Even at `T=256` (`93%` episode completion), sparse binary `0/1` PPO fine-tuning from `66.89%` is saturated and degrades.
   - **Completed & Closed (Rank #3): `hybrid_shards_rolemat_g1` Offline Completed-Q Distillation (`3,000g` Search -> `30,000g` Greedy):**
     - **Shards (`tools/collect_hybrid_shards.py`, `2h 22m 56s`, `2.86s/g`, `seed=500000..502999`):** `70.33%` overall Search WR (`70.8% / 69.8% / 70.4%`, `ante=7.62`, `skip=4.03%`, **`b_black=46.27%`**); harvested `33,939` macro roots (`1,741` ov), `12,228` combat roots (`1,718` ov), `16,486` combat anchors.
     - **Macro Completed-Q (`merged_cq_rolemat_g1`, `3m`):** `val_kl 0.2406 -> 0.1946`, `val_anch=0.00928`, `agree=92.6%`, `flip_acc=2.8%`. Combat ListNet (`combat_hybrid_rolemat_g1`) hit `val_anch_kl=0.03873 > 0.025` (excluded from decoupled eval).
     - **Verified `30,000g` fresh Gold Stake raw greedy (`seed=300000`, `±0.53pp` 95% CI):**
       - Standalone `merged_cq_rolemat_g1/best.pt` ([merged_cq_rolemat_g1_30000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/merged_cq_rolemat_g1_30000.json)): **`67.04%` `[66.51%..67.57%]`** (`+0.15pp`, `ante=7.315`, `blinds=20.046`, **`b_black=30.95% [-2.20pp]`**, `b_plasma=59.65% [-1.85pp]`, `9/15` decks up).
       - Decoupled Macro `merged_cq_rolemat_g1/best.pt` + Combat `jf_s2/ckpt.pt` ([decoupled_rolemat_g1_macro_only_30000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/decoupled_rolemat_g1_macro_only_30000.json)): **`66.99%` `[66.46%..67.52%]`** (`+0.10pp`, `ante=7.32`, `blinds=20.06`, **`b_black=34.10% [+0.95pp]`**, `b_red=71.70%`, `b_checkered=69.15%`, `b_anaglyph=60.60%`, `b_magic=73.95%`).
     - **VERDICT — Track B Pivot:** Single-pass offline Completed-Q distillation of `3,000g` Hybrid Search is statistically flat (`+0.10–0.15pp` inside `±0.53pp` CI). Pivot to **Track B**: (1) fix `joker_filters` + `RustMaskGate` intersection in `tactical_preview.rs`/`policy.py:1322` so `play_masks` strictly obeys active `TRIGGER_JOKER_i` filters; (2) run proven Stake 1..8 -> Stake 8 hard-deck specialists (`b_black` first, targeting `>= 38.2%+` on `3,000g` fresh vs `33.15%`), consolidated via MOPD (`online_distill.py --teacher-map`).
   - **Completed & FAILED Gate — Track B Step 3–4 (`joker_filters` + `RustMaskGate` Fix + `spec_rolemat_black_s1a -> s1b`):**
     - **Step 3 Fix (verified & kept):** Threaded `filtered_core: Option<&CoreCtx>` through `write_tactical_preview_with_core` (`tactical_preview.rs`, `obs.rs`, `mod.rs`) and removed `& ~filter_active` from `_eval_rust_mask_gate` (`policy.py:1320-1323`). Also kept Rust cleanups (`cached_mask` reuse, single-pass `write_deck`, `shared_rayon_pool`). Reverted non-performing Python Phase B speedup tweaks (`bench_sps_opt1` `+0.5%`, `5,560.6` vs `5,530 sps`). Verified: `cargo test -p sim --lib` `65/65`, `maturin develop --release`, `testing.test_phase4` `35/35`.
     - **Stage 1A (`spec_rolemat_black_s1a`, `35.06M` steps, `u=535`, `1h 45m`, `--decks b_black --stake-only 0 --start-frac 0.0 --joker-filters --anchor-kl-coef 0.0 --lr 2e-5->8e-6 --ent-coef 0.0015`, `mean=5,620 sps`, `max=5,830 sps`):** In-loop 300g Gold eval stayed flat below `jf_s2` (`33.15%`): `u=150: eval_g=31.0% (A4.78), eval_s=28.0%, wfg=29.7%`; `u=300: eval_g=29.7% (A4.87), eval_s=31.7%, wfg=29.0%`; `u=450: eval_g=29.0% (A4.81), eval_s=32.0%, wfg=31.0%`; `u=535: eval_g=30.0% (A4.77), eval_s=28.7%, wfg=29.5%` (`EV=0.866, kl=0.0018, ent=0.522`).
     - **Stage 1B (`spec_rolemat_black_s1b`, `35.06M` steps, `u=535`, `1h 43m 57s`, from `s1a/ckpt.pt`, `--decks b_black --stake-only 8 --start-frac 0.0 --joker-filters --anchor-kl-coef 0.0 --lr 1.5e-5->3e-6 --ent-coef 0.0008`, `mean=5,678 sps`, `max=5,868 sps`):** In-loop 300g Gold eval: `u=150: eval_g=31.7% (A4.92), eval_s=30.0%, wfg=31.8% (Ag=4.84)`; `u=300: eval_g=28.3% (A4.63), eval_s=29.3%, wfg=27.2% (Ag=4.55)`; `u=450: eval_g=31.0% (A4.76), eval_s=29.3%, wfg=27.3% (Ag=4.54)`; `u=535: eval_g=31.0% (A4.62), eval_s=29.7%, wfg=26.5% (Ag=4.51)` (`EV=0.877, kl=0.0009, ent=0.446`).
     - **Verified `3,000g` fresh `b_black` Gold Stake raw greedy (`seed=300000`, vs `jf_s2/ckpt.pt` `33.15%`, gate `>= 38.2%`):**
       - `best.pt` (`u=150`, [spec_rolemat_black_s1b_best_3000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/spec_rolemat_black_s1b_best_3000.json)): **`32.53%` `[30.88%..34.23%]`** (`976/3,000`, `ante=4.89`, `blinds=12.75`, **`-0.62pp`**, `Loss A1–8: 602,370,359,307,208,94,37,47`).
       - `ckpt.pt` (`u=535`, [spec_rolemat_black_s1b_last_3000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/spec_rolemat_black_s1b_last_3000.json)): **`28.07%` `[26.49%..29.70%]`** (`842/3,000`, `ante=4.55`, `blinds=11.78`, **`-5.08pp`**, `Loss A1–8: 627,440,424,308,193,101,36,29`; `+160` A1–3 deaths vs `best.pt`).
     - **VERDICT — Track B `b_black` Pure-RL Specialist CLOSED (Failed `>= 38.2%` Gate by `-5.67pp`):** Fine-tuning `jf_s2` with pure `0/1` PPO — whether 15-deck (`T=64`/`T=256`) or single-deck `b_black` (`spec_rolemat_black_v1 = 34.43%`, `s1a -> s1b = 32.53% / 28.07%`) — degrades past `~66.9%` (`b_black ~33%`). Note: Hybrid Search already achieves **`46.27%` `b_black` (`3,000g` shard)** / **`74.30%` overall (`1,000g`)** on this exact same model! Next: re-plan around structural obs/reward/architecture upgrades (e.g., `shop_preview.rs` `econ_ev` rental/perishable fix, `deck_seal_tokens`, `reward_blind` annealing from scratch, fresh `d512` `rolemat + fixed joker_filters` RL run, or scalable online/search-based policy improvement beyond single-pass 3k-game distillation).

### 4.16 Phase C — `Foundation v2` (`econ_ev` + `face_down` Deck Bugfix + `deck_seal_tokens` + `joker_filters` from Step 0) & Formal Closure of `10k+ sps` `d512` Goal

1. **Secondary Goal Formally Dropped (`10k+ sps` on `d512 × 12L`):**
   - **Roofline proof (RTX 5090, 32 GB, `OBS=9487`, `E=1024, T=64, mb=4096, ub=2048`):** `update` alone takes `~5.75s` (`65,536 / 5.75s = 11.4k sps` hard theoretical ceiling even at `0.00s` collect). `DoubleBufferedRolloutCollector` already overlaps Rust CPU `env.step()` with GPU `model.act()`. Reverted Python Phase B tweaks (`attn_bias`, `len_round=16`, chunking, etc.) yielded only `+0.5%` (`5,560.6` vs `5,530 sps`). Steady-state `5,620–5,680 sps` (`~20.4M steps/hr`) is not the bottleneck — algorithm, obs, and curriculum are.

2. **Root Causes Found by `PPO Collapse & 70%+ Breakthrough Auditor`:**
   - `rl_d512_rolemat_v1` did **not** escape the pure-`0/1`-PPO ceiling — it climbed *up to* it (`59.82% -> 66.34%`) and itself degraded after `u=3815` (`>u4500`: `win_fresh_gold 0.583 -> 0.540`, `ent 0.495 -> 0.579`, `eval@4500=60.22%`).
   - `joker_filters` bolted onto `jf_s1`/`jf_s2` trained with the old `RustMaskGate` bug (`& ~filter_active`), driving `act_jfilter_share` to `0.0011 -> 0.0002` (dead gate!).
   - **`shop_preview.rs` DOUBLE Bug (Fixed):** (a) `row[5]` wiped `econ_ev` on every Rental/Perishable joker (~51% of Gold Stake shops) and hid profitable Rental econ jokers behind `1.0`; (b) **BONUS CATCH during unit testing:** `est_econ_joker_ev` filtered `!(hide_face_down && pc.core.face_down)` across `g.areas.deck` — and in Shop all 52 deck cards have `face_down=true`, silently zeroing **`Cloud9`, `Mail`, `ReservedParking`, and `RoughGem`** in every single shop! Both fixed (net EV incl. `-$3` rental upkeep, 7 missing econ jokers added, `OBS_SIZE=9487` preserved, `66/66` Rust tests pass).
   - **Missing `deck_seal_tokens` (Added):** 4 summary tokens (`Gold/Red/Blue/Purple`) reading both full-deck (`ds[:, 0, 68:72]`) and unseen/remaining (`ds[:, 1, 68:72]`) seal counts via `Linear(2, d) + Embedding(4, d)` right after `deck` token (`prefix_tokens`: `7 -> 11`).
   - **Every `rolemat` RL run used `reward_blind=0.0` from step 1:** `rl_d512_rolemat_v2` tests smooth `reward_blind: 0.0025 -> 0.0` annealing over `600u` (strictly inside `hl_gauss_pwin`'s `[-0.06, 1.06]` support: `24 * 0.0025 + 1.0 = 1.06`).

3. **Verified Phase C Results (`distill_d512_rolemat_v2` ✅, `rl_d512_rolemat_v2` ❌ Early-Killed at `u=633`):**
   - **Teacher Compatibility Check (`rl_d512_rolemat_jf_s2/ckpt.pt`, `300g` `seed=300000`, rebuilt wheel):** **`68.67%` `[63.21%..73.65%]`** (`ante=7.45`, `blinds=20.54`; passed `>= 66.0%` gate).
   - **Fresh Student `distill_d512_rolemat_v2` (`u=1000`, `32.77M` steps, `2h 34m 32s`, `3,557 sps`, `kl=0.026, top1=95.7%, pk=77.2%, vmae=0.009`):**
     - **Verified `5,000g` fresh raw greedy (`seed=300000`, [distill_d512_rolemat_v2_last_5000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/distill_d512_rolemat_v2_last_5000.json)):** **`66.22%` `[64.90%..67.52%]`** (`mean_ante=7.27`, `blinds=19.94`, `b_black=32.04%`, `b_blue=83.53%`, `b_plasma=63.66%`, `b_nebula=57.96%`, `b_anaglyph=60.96%`, `b_ghost=75.38%`, `b_checkered=69.67%`) — **99.0% recovery** of `jf_s2` (`66.89%`)!
     - *(Unresolved minor bug note: `online_distill.py` logged `0.33%–1.67%` in-loop eval & `15.5%` `rollout_win`, yet standalone `compile_model=True` `eval.py` got `63.33%` matching eager `64.00%` on `150g` `seed=200000`.)*
   - **`rl_d512_rolemat_v2` (`80M` planned, **KILLED at `u=633` / `41.48M` steps**, `mean=5,346 sps`, `max=5,497 sps`, `--reward-blind 0.0025->0.0` over `600u`, `--start-frac 0.15->0.0` over `1000u`, `--lr 1.5e-5->5e-6`, `--ent-coef 0.0012`):**
     - `u=1..5`: `act_jfilter_share=0.00110–0.00134`, `skip_rate=2.4–3.0%`, `EV=0.866–0.891`, `ent=0.28->0.62`.
     - `u=300` (`19.66M`): `eval_g=63.67%` (`A7.06`), `eval_s=59.33%`, `win_fresh=51.33%`, `win_pool=59.90%`, `act_jfilter_share=0.00041`.
     - `u=600` (`39.32M`): **`eval_g=56.33%` (`A6.68`)**, `eval_s=55.67%`, **`win_fresh=50.48%`**, `win_pool=57.90%`, `act_jfilter_share=0.00035`.
     - `u=633` (`41.48M`, killed): **`win_fresh=46.65%` (`A6.08`)**, `win_pool=57.80%`, `act_jfilter_share=0.00034`, `skip_rate=6.3%`, `kl=0.0012`, `ent=0.53`, `EV=0.858`.
   - **VERDICT — Phase C RL Killed (`u=600` gate tripped cleanly):** Even with fixed `shop_preview.rs` `econ_ev` + `mail_fd=52` fix + `deck_seal_tokens` + `joker_filters` from step 0 + `reward_blind` annealing, single-stage PPO from `66.22%` collapsed (`63.67% -> 56.33%`, `win_fresh 51.3% -> 46.7%`). Notice **`distill_d512_rolemat_v2/last.pt` (`66.22%` 5k) is clean and preserved** — AND **`rl_d512_rolemat_jf_s2/ckpt.pt` (`66.89%` 30k / `74.30%` 1k Hybrid Search)** remains our best verified policy!

4. **CRITICAL FORENSIC ROOT-CAUSE CATCH — `RoleMatEntityEncoder` Fused-Adam Stale Cache Bug (Fixed!):**
   - **Root cause (`optim.py:42, 72, 114, 123` + `entity_encoder.py:513-544`):** Commit `99d7551` (`12/23/2026`) moved all 13 `center_enc.*` parameters into `torch.optim.Adam(..., fused=True)`, whose fused CUDA kernel mutates `param.data` in-place **without bumping `param._version`** (`0 -> 0`). Consequently, `RoleMatEntityEncoder.weight_table()` hit its `_tbl_cache_key` on **every** `@torch.no_grad()` rollout and in-loop eval — freezing `center_enc` at `u=0` (or `u=9` random init in `online_distill.py` -> **`0.33%` eval** & `15.5%` `rollout_win`!) while training updated the live table.
   - **Silent damage since Dec 23 (`v1 >u3815`, `jf_s1/s2`, `v3_clean`, `t256_v1`, `black_s1a/s1b`, `distill_v2`, `rl_v2`):** In `rl_d512_rolemat_v2`, `center_enc` drifted `4.16%` RMS (`max_diff=0.0274`), causing `approx_kl=0.00064` (>50% of `target_kl=0.0012`) pure stale-vs-live off-policy logp corruption before any gradient step, AND `-3.67pp` in-loop eval gap (`56.33%` stale vs `60.00%` fresh standalone on `150g`).
   - **Additional `>= 66%` PPO drift factors:** Uncontrolled entropy inflation (`ent_target=0.0`, `ent 0.30 -> 0.56–0.63`, `act_jmove_share 0.066 -> 0.024`), `kl_max_factor=2.0` inflating `lr` `+56%` in `v1 >u3815`, and `BatchedMuon` full-rank unit-norm noise amplification under low-SNR `0/1` GAE at `anchor_kl=0`.
   - **Fixes applied:** Added `RoleMatEntityEncoder.invalidate_cache()` called on `torch.is_grad_enabled()`, `train(mode)`, and `register_load_state_dict_post_hook`; capped `config.py:kl_max_factor` `2.0 -> 1.0`; added `test_rolemat_cache_invalidates_after_fused_adam_step`. Launching `rl_d512_rolemat_v3_fixed` (`80M` steps, `lr=6e-6->2e-6`, `ent_target=0.42`, `ent_coef=0.0004`, `ent_coef_max=0.0012`, `anchor_kl=0.015->0.003`, `start_frac=0.10->0.0`, `reward_blind=0`).
   - **Zero-peeking hygiene fix (`obs.rs:398-401`, ✅ verified & rebuilt):** Added `.filter(|_| g.shop.voucher_seen)` on `scalars[43]` (matching `obs/encode.rs:111`), closing the pre-first-shop and boss-cashout-to-next-shop voucher leak (`66/66` Rust tests passed, release wheel rebuilt).

5. **ALL-TIME RECORD — `rl_d512_rolemat_v3_fixed` (`80.02M` steps, `u=1221`, `4h 44m`, `mean=4,864 sps`, `max=5,123 sps`) — ✅ `68.17%` RAW GREEDY (`+1.28pp`, `~4.8σ`, STILL RISING!):**
   - **Strictly monotonic climb across EVERY eval (zero collapse!):**
     - `u=300` (`19.66M`): `eval_g=64.00% (A7.27)`, `eval_s=63.00%`, `win_fresh=58.95%`, `win_pool=60.90%`
     - `u=600` (`39.32M`): `eval_g=64.33% (A7.22)`, `eval_s=64.67%`, `win_fresh=58.78%`, `win_pool=61.98%`
     - `u=900` (`58.98M`): `eval_g=65.33% (A7.24)`, `eval_s=67.00%`, `win_fresh=59.43%`, `win_pool=62.55%`
     - `u=1200` (`78.64M`): `eval_g=66.33% (A7.33)`, `eval_s=65.67%`, `win_fresh=59.80%`, `win_pool=62.75%`
     - `u=1221` (`80.02M`): **`eval_g=67.00% (A7.32)`**, **`eval_s=68.00%`**, **`win_fresh=60.18% (A6.94)`**, **`win_pool=62.75%`**, `EV=0.865`, `kl=0.0003`, `ent=0.515`.
   - **Verified `30,000g` fresh Gold Stake raw greedy (`seed=300000`, `best.pt == ckpt.pt` @ `u=1221`, [rl_d512_rolemat_v3_fixed_last_30000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/rl_d512_rolemat_v3_fixed_last_30000.json)):**
     - **Overall:** **`68.17%` `[67.64%..68.69%]`** (`20,451/30,000`, `mean_ante=7.44`, `blinds=20.33`) — **`+1.28pp` (`+384` net wins, non-overlapping 95% CI!)** over `jf_s2/ckpt.pt` (`66.89%` `[66.36%..67.42%]`), and **`+1.95pp`** over `distill_v2/last.pt` (`66.22%` 5k)!
     - **Per-deck (`2,000g` each):** `b_yellow 82.85%`, `b_blue 82.60%`, `b_zodiac 75.95%`, `b_ghost 75.70%`, `b_magic 72.35%`, `b_green 72.05%`, `b_abandoned 71.20%`, `b_red 70.70%`, `b_painted 69.90%`, `b_checkered 68.20%`, `b_anaglyph 63.45%`, `b_erratic 63.10%`, `b_plasma 60.25%`, `b_nebula 58.50%`, **`b_black 35.75%` (`+2.60pp` vs `jf_s2` `33.15%`, all-time raw `b_black` record!)**.
     - **Loss distribution:** `A1=1503(5.0%) A2=1177(3.9%) A3=1209(4.0%) A4=1301(4.3%) A5=1681(5.6%) A6=1375(4.6%) A7=671(2.2%) A8L=632(2.1%) Win=20451(68.2%)`.
   - **VALIDATED BREAKTHROUGH:** Fixing the `RoleMatEntityEncoder` fused-Adam stale cache bug + `kl_max_factor=1.0` + `ent_target=0.42` + gentle `anchor_kl` + `shop_preview.rs` `econ_ev`/`mail_fd=52` fix + `deck_seal_tokens` turned a `-9.9pp` collapse into a rock-solid monotonic climb **`66.22% -> 68.17%` (`+1.95pp` in `80M` steps / `4h 44m`)** with **zero plateau signs** — validated trajectory straight toward **`70–72%+` raw greedy** (and **`75%+` Hybrid Search**)!

6. **ALL-TIME RECORD — `rl_d512_rolemat_v3_leg1_500m` (`500.04M` steps, `u=7630`, `~29h`, `voucher_seen`-clean wheel) — ✅ `71.31%` RAW GREEDY (`+3.14pp` vs `v3_fixed`, `15/15` DECKS UP!):**
   - **Verified `30,000g` fresh Gold Stake raw greedy (`seed=300000`, zero search, zero solver, [rl_d512_rolemat_v3_leg1_500m_last_30000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/rl_d512_rolemat_v3_leg1_500m_last_30000.json)):**
     - **Overall:** **`71.31%` `[70.80%..71.82%]`** (`21,393/30,000`, `mean_ante=7.53`, `blinds=20.64`) — **`+3.14pp` (`+942` net wins, `~12σ`!)** vs `v3_fixed/ckpt.pt` (`68.17%`), **`+4.42pp`** vs `jf_s2/ckpt.pt` (`66.89%`), and **`+10.82pp`** vs `rl_mgt_dapo_v1/best.pt` (`60.49%`)!
     - **Per-deck (`2,000g` each, delta vs `v3_fixed`):** `b_blue 86.45% (+3.85)`, `b_yellow 85.35% (+2.50)`, `b_ghost 80.40% (+4.70)`, `b_zodiac 78.85% (+2.90)`, `b_magic 77.45% (+5.10)`, `b_red 74.45% (+3.75)`, `b_green 74.05% (+2.00)`, `b_checkered 73.75% (+5.55)`, `b_abandoned 73.05% (+1.85)`, `b_painted 71.00% (+1.10)`, `b_anaglyph 68.15% (+4.70)`, `b_erratic 66.20% (+3.10)`, `b_plasma 62.40% (+2.15)`, `b_nebula 60.30% (+1.80)`, **`b_black 37.80% (+2.05)`**!
     - **Loss distribution:** `A1=1410(4.7%) A2=1328(4.4%) A3=1168(3.9%) A4=1202(4.0%) A5=1386(4.6%) A6=1099(3.7%) A7=541(1.8%) A8L=473(1.6%) Win=21393(71.3%)`.
     - **Training health:** `win_fresh` (4k rolling Gold) climbed `59.85% (u500) -> 62.20% (u1000) -> 63.60% (u3500) -> 64.35% (u5500) -> 64.30% (u7500)`; `kl=0.00015–0.00023`, `ent=0.509–0.524`, `act_jmove_share=0.042–0.055`, `sps=4,603–4,922`.
   - **Strong Pass Gate (`>= 70.0%`) CLEARED by `+1.31pp`:** Ready for **Leg 2 (`500M` steps, refreshed `--anchor-weights` to `leg1_500m/ckpt.pt`, `lr=3e-6->1e-6`, `ent_target=0.36->0.30`, targeting `73–74.5%+` raw greedy)**.

### 4.17 Empirical Eval-Greedy vs. Fresh-Gold Calibration & `leg1_500m` Projection (`12/27/2026`)

1. **Cross-Run `Eval Gold Greedy Win%` vs. `Fresh Gold-Stake Win% (EMA)` (`>= 25M` elapsed steps, `n=686` pairs across `33` non-specialist all-deck runs; single-deck `rl_spec_*` / `rl_bblack_*` excluded):**
   - A **constant logit shift** outperforms both flat additive and multiplicative models across the full `5%–62.5%` range:
     - **Logit shift:** `logit(eval) = logit(fresh) + Δ` (`Δ = +0.3326`, SE `0.0070`) — **`RMSE=3.27%`, `MAE=2.40%`, `R²=0.9614`**.
     - Additive (`fresh + 7.29%`): `RMSE=3.71%`, `MAE=2.79%`, `R²=0.9503`.
     - Multiplicative (`1.1843 × fresh`): `RMSE=3.55%`, `MAE=2.77%`, `R²=0.9545`.
     - Linear (`1.1092 × fresh + 3.23%`): `RMSE=3.35%`, `MAE=2.52%`, `R²=0.9596`.
   - Subset shifts (very stable):
     - All non-spec (`n=686`): **`+0.3326`** (SE `0.0070`)
     - Gold-only, no pool (`n=227`): **`+0.3711`** (SE `0.0073`, mean `+9.13%`)
     - `d512` Gold-only, no pool (`n=181`): **`+0.3877`** (SE `0.0074`, mean `+9.52%`)
     - Active leg `rl_d512_rolemat_v3_leg1_500m` (`n=5`): **`+0.3510`** (SE `0.0241`, mean `+7.86%`, ratio `1.127×`)
   - **Dashboard constant (`training/metrics/plots.py`):** `_EVAL_GREEDY_LOGIT_SHIFT = 0.35` (midpoint of all-run `+0.333` and Gold-only no-pool `+0.371`, matching `leg1` `+0.351`), plotted from `gold_50m` (`min_elapsed_m=55.0`) as `"Est. Gold Greedy Win% (50M Avg)"` (`#ff9233`, dotted, `alpha=0.65`, `zorder=6`). Rule of thumb at `62–65%` fresh: **Eval Gold Greedy ≈ Fresh + `7.5%–8.3%`** (`~1.12–1.13×`).
   - Entropy residual check (`d512`, `n=252`): `corr(Δlogit, ent) = -0.118` (negligible; `ent` stays tightly controlled in `0.41–0.52`).

2. **`rl_d512_rolemat_v3_leg1_500m` Growth Curve & Stopping Estimate (snapshot @ `192.54M / 500M`, `4,564 sps` = `16.43M steps/hr`):**
   - **Lag/warmup caveat:** Fitting an asymptote directly to the unshifted 50M rolling average from `t=55M` understates the cap (`62.87%`) because the `5M–15M` warmup ramp (`57.5–58.5%`) is still exiting the window, even though raw `[180M, 192M)` is already **`62.95%`**.
   - **Warmup-free fits:**
     - Lag-corrected 50M avg (`t>=65M`, center `t-25M`): **Log** `56.905 + 1.080·ln(t)` (`R²=0.9750`) vs Linear `60.674 + 0.01127·t` (`R²=0.9294`).
     - Independent raw 10M bins (`t>=25M`, `n=17`): **ExpSat** `63.924 - 3.855·e^(-t/158.4)` (`R²=0.8759`, pessimistic), **Log** `56.632 + 1.152·ln(t)` (`R²=0.8687`, base case), Linear `60.526 + 0.01254·t` (`R²=0.8628`, optimistic — raw slope slowed from `+1.26%/100M` on `[10M, 100M)` to `+0.74%/100M` on `[100M, 195M)`).
   - **Projections (Log base case -> `logit+0.333..0.371`):**
     - `300M` (`18.3h` total): `63.1–63.2%` fresh → **`70.4–71.3%`** Eval Gold Greedy
     - `500M` (`30.4h` total, `~18.7h` left): `63.6–63.8%` fresh → **`70.9–71.9%`** Eval Gold Greedy
     - `1,000M` (`60.9h` total): `64.4–64.6%` fresh → **`71.6–72.6%`** Eval Gold Greedy (only `+0.7–0.8%` over `500M`)
   - **Recommendation:** Finish the planned `500M` leg (~`71–72%` Eval Gold Greedy cap); do not extend past `500M` unless raw `[300M, 500M)` maintains a slope `>= +0.8%/100M`.

### 4.18 Leg 2 (`73.59%`), 10k Weak-Point Audit, & Pre-Leg-3 Mechanic Wake-Up Gate (`12/30/2026`)

1. **Leg 2 Completed (`rl_d512_rolemat_v3_leg2_500m`, `500M` steps, `u=7630`, `~4,524 sps`):**
   - Verified `30,000g` fresh Gold Stake raw greedy (`seed=300000`): **`73.59%`** (`b_black=39.25%`, `+2.28pp` vs `leg1_500m` `71.31%`).
   - `10,000g` balanced weak-point audit (`seed=500000`, `tools/audit_leg2_bot_10k.json`): **`72.48%`** (`b_black=43.93%`, `b_blue=87.86%`).
   - `496`-seed BU head-to-head (`tools/audit_leg2_bu_seeds.json`): `494/496` (`99.60%`) A1 Boss RNG parity, **`71.11%` (`352/495`)** Gold Stake WR (`140` `BU_win_or_A8 & Bot_loss`).
   - Full analysis with 600h+ human comments: [leg2_10k_weakpoint_audit.md](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/notes/audits/leg2_10k_weakpoint_audit.md).

2. **Key Audit Outliers (`Bot 10k` vs `495 Gold Stake BU VODs`):**
   - **Dead `TRIGGER_JOKER` gate (`jmove_gate.bias=-3.06`, `act_jfilter_share=0.000397`, live probe `jmove_gate(ro)=-8.85` -> `P=0.00060`):** `j_dna` **`0.9%`** (`0.004/r` vs BU `84.8%`), `j_trading` **`0.6%`** (`0.001/r` vs `95.5%`), `j_sixth_sense` **`0.0%`** (vs `93.3%`), `j_square` **`16.6%`** (`0.88/r` vs `86.2%`, `7.73/r`), `j_obelisk` (`0.10/r`, `203` resets vs `0.27/r`), `j_wee` (`1.11/r` vs `16.55/r`), `j_hit_the_road` (`0.07/r` vs `0.88/r`).
   - **`j_red_card` (`0.20/r` vs `1.50/r` BU):** `SKIP_PACK` on Arcana/Celestial was `0/183,225` (`0.000%`); live probe `P(SKIP_PACK | j_red_card)=0.00126` (median `0.000007`).
   - **Copier / Boss / Early-hand gaps:** `j_brainstorm` shop buy **`17.6%`** vs `j_blueprint` **`65.5%`** (BU: `50.5%` vs `70.0%`); `copy j_certificate` `30.6%` vs `90.7%`; `j_luchador` unsold during lethal active Boss Blind (`8E5WQSE7`); `b_black` R1 loss `10.0%` vs BU `0%`.
   - **Already moving on pure PPO:** `skip_rate` dropped monotonically `16.1% (u=1) -> 5.3% (u=7630)`.

3. **Four Stress-Test Traps Fixed Before Launching Leg 3:**
   1. **`anchor_kl` re-kill trap:** `unblock_joker_filters` (`jmove_gate=0, bias=log(0.08/0.92), verb_head[JOKER_FRONT_]=0`) is now applied identically to **both** `net.model` and `anchor.model` (alongside `rc_skip_gate` on both) so initial `anchor_kl = 0.000` on both woken heads.
   2. **`RedCard` `SKIP_PACK` gate (`--rc-skip-gate`):** Learnable `rc_skip_gate = Linear(d, 1)` (`weight=0, bias=log(0.15/0.85)`) applied *only* when an active, non-debuffed, face-up `j_red_card` is held inside an open pack with legal pack cards; routed to Adam (not Muon).
   3. **Category-balanced mechanic-exposure start pool (`training/weights/mechanic_start_pool`):** Built from `scraped_start_pool` covering `j_dna`, `j_trading`, `j_sixth_sense`, `j_square`, `j_obelisk`, `j_red_card`, `j_ceremonial`, `j_brainstorm`, `j_wee`, `j_hit_the_road`, `j_certificate`, `j_perkeo`, `j_luchador`, `4oak_lvl4plus`, and `anaglyph_2plus_dbl` (`start_frac=0.08->0.04`, keeping `>= 92%` fresh runs).
   4. **Zero-peeking Rust obs hygiene (`OBS_SIZE=9487` preserved, `69/69` Rust tests):** Added `Joker::Certificate` + `Brainstorm` scoring-target checks to `structural_order_suboptimal`, `Joker::Luchador` active-boss sell indicator to `write_shop_econ` in `SelectingHand`, and chip-sum tie-break (`outs >= 4` guarded) to `discard_preview.rs`.

4. **Pre-Leg-3 Pilot Go/No-Go Gate (`rl_d512_rolemat_v3_leg3_pilot`, `25M` steps, `u=382`, `1h 39m 8s`, `4,933–4,993 sps`) — ✅ ALL GATES PASSED:**
   - **Zero-shot compatibility (`leg2_500m/ckpt.pt`, rebuilt wheel, `3,000g` `seed=300000`, [leg3_pre_zeroshot_3000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/leg3_pre_zeroshot_3000.json)):** **`74.00%` `[72.40%..75.54%]`** (`mean_ante=7.70`, `blinds=20.99`, `b_black=37.50%`, `b_blue=91.00%`; gate `>= 71.8%` passed).
   - **Pilot `10,000g` fresh raw greedy (`seed=300000`, [leg3_pilot_10000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/leg3_pilot_10000.json)):** **`73.25%` `[72.37%..74.11%]`** (`mean_ante=7.67`, `blinds=20.93`, **`b_black=38.68%` (`258/667`)**; gates `>= 73.0%` & `b_black >= 37.0%` passed).
   - **Pilot stability:** `kl=0.00016`, `ent=0.530` (matches Leg 2 equilibrium `0.514`), `EV=0.880`, `win_pool=66.3%`, `win_fresh=61.7%` (peak `63.5%` @ `u350`, slightly below Leg 2 `65.3%` due to live `TRIGGER_JOKER`/`RedCard` exploration), `eval_sampled` (`300g`) `62.0% -> 71.7%`.
   - **Mechanic wake-up probe ([probe_mechanics_leg2_base.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/probe_mechanics_leg2_base.json) -> [probe_mechanics_leg3_pilot.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/probe_mechanics_leg3_pilot.json)):**
     - `act_jfilter_share`: `0.000397 -> 0.00626` (**`15.8×`**, gate `>= 0.003` passed).
     - `overall_jf.p_jf_mean`: `0.00096 -> 0.05013` (**`52×`**, `p_med: 0.00018 -> 0.04892`, gate `>= 0.02` passed).
     - `red_card_skip_pack`: `p_mean: 0.00529 -> 0.10643` (**`20×`**), `p_med: 0.00001 -> 0.10961`, `max: 0.105 -> 0.853`, **`greedy: 0.0% -> 3.3%`** (gate `>= 0.05` passed).
     - `luchador_boss_sell`: `p_mean: 0.229 -> 0.233`, `greedy: 25.0%` (`n=4`).
   - **Launched full `750M`-step Leg 3 (`rl_d512_rolemat_v3_leg3_750m`)** from `rl_d512_rolemat_v3_leg3_pilot/ckpt.pt` (both `--weights` & `--anchor-weights`, `--rc-skip-gate`, no re-unblock, `start_frac=0.075->0.03`, `lr=2.4e-6->8e-7`, `anchor_kl=0.006->0.001`, `ent_target=0.325->0.25` over `11,000u`).
   - **1-hour health check (`u=304`, `19.92M/750M` steps, `RUNNING`):** `0` NaN/empty entries; `sps`: mean **`4,943.8`** (`min=4,538`, `max=5,141`, ~`41h` remaining); `win_fresh`: `61.8% (u50) -> 65.2% (u290) -> 64.0% (u304)` (already back near Leg 2's `65.3%` peak!); `win_pool`: **`65.1% -> 67.7%`**; `kl=0.00013–0.00033`, `anchor_kl=0.0396`, `ent=0.50–0.54`, `EV=0.86–0.89`, `skip_rate=5.2%`, `act_jfilter_share=0.00449` (`11.3×` Leg 2's `0.000397`).

---

### 4.19 Post-Leg-3 Holistic Roadmap (`76–78% -> 85% -> 90%+` Gold Stake WR) (`12/31/2026`)

1. **Leg 3 Final Results (`rl_d512_rolemat_v3_leg3_750m/ckpt.pt`, `u=9,546`, `625.61M` steps) — ✅ `75.29%` ALL-TIME RAW GREEDY (`+1.69pp` vs Leg 2, `14/15` DECKS UP!):**
   - **Verified `100,000g` fresh Gold Stake raw greedy (`seed=300000`, [rl_d512_rolemat_v3_leg3_750m_last_100000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/rl_d512_rolemat_v3_leg3_750m_last_100000.json)):**
     - **Overall:** **`75.29%` `[75.02%..75.55%]`** (`75,285/100,000`, `mean_ante=7.80`, `blinds=21.30`) — **`+1.69pp`** vs Leg 2 `30k` (`73.59%`), **`+3.98pp`** vs Leg 1 `30k` (`71.31%`), **`+14.80pp`** vs `rl_mgt_dapo_v1` (`60.49%`).
     - **Per-deck (`6,666–6,667g` each, delta vs Leg 2 `30k`):** `b_yellow 88.48% (+1.08)`, `b_blue 87.72% (+1.22)`, `b_ghost 82.14% (+1.79)`, `b_zodiac 81.86% (+1.16)`, `b_magic 80.65% (+1.05)`, `b_red 77.88% (+2.88)`, `b_abandoned 77.73% (+1.38)`, `b_checkered 77.34% (+1.44)`, `b_green 76.54% (-0.26)`, `b_painted 75.71% (+0.46)`, `b_anaglyph 71.74% (+2.84)`, `b_erratic 71.54% (+2.54)`, `b_plasma 71.38% (+2.38)`, `b_nebula 66.82% (+2.92)`, **`b_black 41.76% (+2.51, A=5.63)`**.
     - **Loss distribution:** `A1=3531(3.53%) A2=3374(3.37%) A3=3035(3.04%) A4=3365(3.37%) A5=4383(4.38%) A6=3533(3.53%) A7=1659(1.66%) A8L=1835(1.83%) Win=75285(75.28%)`.
     - **Final training metrics (`u=9,544–9,546`):** `win_fresh=66.9%–67.0%` (`A7.29–7.30`), `win_pool=70.8%–70.9%`, `EV=0.867–0.877`, `kl=0.00015–0.00017`, `ent=0.507–0.517`, `anchor_kl=0.131–0.140`, `skip_rate=5.2%–5.9%`, `act_jfilter_share=0.00095–0.00121`, `lr=1.68e-6`, `sps=3,778–3,896`.
     - **Note on early Stage 1 attempt (`01:44`):** `train_detached_critic.py` OOM'd at `np.stack(obs_rows)` (`~41.4 GB` peak in 30 GiB WSL2 VM); fixed immediately by streaming `(ro, ctx)` into `fp16` per step (~`0.75 GB` total) + incremental `.bu.pt`/`.mc.pt` cache checkpointing.
   - **`--rc-skip-gate` SUCCEEDED (live CPU probe on `ckpt_004500.pt`):** Red Card `SKIP_PACK` stayed genuinely alive (`p_mean=5.3%`, `p_med=2.9%`, `max=91.5%`, `greedy=3.3%`) without collapsing.
   - **`joker_filters` v1 COLLAPSED (`jmove_gate=-5.91`, `act_jfilter_share=0.00096`, `greedy=0.0%` across all 7 probed jokers):** Root causes audited & confirmed:
     1. **23/36 v1 jokers banned kickers** (`elig = m` on "at-least-one-card" jokers like `Photograph`, `Mail`, `Wee`, `HitTheRoad`, `Castle`, `EvenSteven`), making `TRIGGER_JOKER` strictly worse than normal play and dragging down the single shared `jmove_gate` for the valid jokers (`DNA`, `Trading`, `SixthSense`, `Square`, `RideTheBus`, etc.).
     2. **4 v1 Rust filter bugs:** `Blackboard` + `Smeared` misclassified red cards; `CardSharp`/`Obelisk` HighCard-only used `lo=1, hi=5`; `Trousers` omitted `FlushHouse`; `SixthSense` didn't check consumable room.
     3. **Single global `jmove_gate` coupling + `BatchedMuon` misrouting:** `"jmove_gate."` was missing from `optim.py:heads` (so `1×512` `jmove_gate.weight` sat inside `BatchedMuon`), and one shared scalar couldn't simultaneously fire `DNA` at `95%` and suppress bad filters at `0%`.
     4. **External comparison synthesis ([leg2_vs_friend_joker_comparison.md](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/notes/audits/leg2_vs_friend_joker_comparison.md)):** Validated that our missing high-EV jokers (`DNA`, `Trading`, `SixthSense`, `RedCard`, `Ceremonial`) suffer from multi-step discovery sparsity under pure terminal `0/1` RL.

2. **Pre-Built & Verified Code Upgrades (Ready to Install Immediately After Leg 3 Completes):**
   - **`joker_filters` v2 (`sim/src/balatro/joker_filters.rs` + `policy.py` + `io.py` + `optim.py` + `anchor.py`):**
     - Pruned `36 -> 13` exact structural jokers (`Dna`, `SixthSense` w/ room check, `Square`, `Half`, `Trading`, `RideTheBus`, `Blackboard` w/ `pc.is_black(smeared)`, `Baron`, `ShootTheMoon`, `ReservedParking`, `CardSharp` & `Obelisk` w/ HighCard `lo=1, hi=1`, `Trousers` w/ `FlushHouse`). (`Burnt` excluded cleanly since `PickLoop` already triggers it `0.628/round` naturally.)
     - Added **`--joker-filter-direct`**: freezes `jmove_gate` (also excluded from `BatchedMuon`) and computes `lse_other`-centered direct per-joker logits (`jf_logits = lse_other + logits`, attached — matching `rc_skip_gate` math). Analytically, `lse_other` cancels (`P(jf_i) = exp(z_i) / (1 + sum_j exp(z_j))`), giving exact scale invariance across live Leg 3's `+7.5..+11.5` logit scale, zero cross-gradient into non-filter actions, independent `0%..99%` per-joker control, and zero step-0 `anchor_kl` migration parity (`verb_head[9].weight=0, bias=-3.5` on both policy & anchor).
   - **Temporary Annealed Mechanic Shaping (`mech_flags: u8` in `balatro/mod.rs` + `collector.py` + `train.py`, default OFF):**
     - 5 anti-exploit bits emitted from Rust `BalStepInfo.mech_flags`:
       - `bit 0` (`DNA`): Hand-1 solo play on a **quality card** (`!debuff && (enh != Base || edition || seal || rank >= Q || (2 && Wee))`) that actually creates a card (blocks plain `3♣` cloning). Per-ep cap `<= 5`.
       - `bit 1` (`RedCard`): `SkipPack` with `softlocks == softlocks0` & `RedCard` `ab.mult` increased. Per-ep cap `<= 5`.
       - `bit 2` (`Ceremonial`): `SelectBlind` & `Ceremonial` `ab.mult` increased (`Invisible`/`Ankh`-immune). Per-ep cap `<= 5`.
       - `bit 3` (`Trading`): Discard-1 solo discard on a **non-precious card** (`!seal && !edition && !Glass/Steel/Gold`) that destroys the card. Per-ep cap `<= 5`.
       - `bit 4` (`SixthSense`): Hand-1 solo non-debuffed non-stone `6` with consumable room that destroys the `6` & adds a Spectral. Per-ep cap `<= 3`.
     - Applied **AFTER** `dyn_reward` in BOTH `RolloutCollector` and `DoubleBufferedRolloutCollector` (`aux.win` stays 100% pure `{0,1}`).
     - **Strict `hl_gauss_pwin` Safety Math:** `B_max = --mech-bonus-ep-cap 0.03` (`coef=0.005`, annealed `1.0 -> 0.0` over `2,500u` = first ~22% of Leg 4) keeps max return `1.03` strictly inside `hl_gauss_pwin`'s `[-0.06, 1.06]` support (`~96.5%` unclipped mass, `<= 1.2e-5/update` target drift -> zero critic shock, and `33×` smaller than `+1.0` winning -> impossible to override winning or repeat `toggle_cost`). Raw per-bit counts (`mech_dna..mech_six`) are logged in `metrics.csv` even after annealing to `0.0`.
   - **Stage 1 Critic / Search / Eval / Curriculum Fixes:**
     - `balatro/mod.rs`: `solve_combat` & `solve_combat_with_picks_mode` return `None` when `active_joker_filters != 0` (fixes `illegal=1` under `--combat-solver` + `--joker-filters`).
     - `tools/train_detached_critic.py` & `tools/bench_critic_mc.py`: consistent `--combat-solver` (default `False` matching raw greedy!) and `--no-greedy` (default greedy `True`), plus fixed `sel_vmap < 0` check on `no_pick_legal`.
     - `search.py`: forced `_SKIP_PACK_ID` arm on `Pack` states in `_select_macro_vine_actions` so Macro-Vine can evaluate Red Card pack skips.
     - `eval.py`: fixed sampled pass forwarding (`joker_filters`, `combat_net`, `combat_ante_max`), fixed `evaluate_with_search(..., decks=eval_decks)` & `batched=`, and added **`--deck-weights "b_black=...,b_plasma=..."`** for apples-to-apples 15-deck specialist-routed evaluation.
     - `curriculum.py`: fixed empty-deck-filter fallback so single-deck specialist runs (`--decks b_black`) fall back cleanly to 100% fresh starts instead of leaking all 15 decks from the pool.

3. **Execution Sequence After Leg 3 Completes (`~Jan 1 Morning`):**
   - **Stage 0 — Leg 3 Final `30,000g` Eval on Native v1 Wheel (`~35 min`, pure Leg 3 baseline BEFORE upgrading wheel):**
     ```bash
     python -m training.reinforcement.eval \
       --weights training/weights/rl_d512_rolemat_v3_leg3_750m/ckpt.pt \
       --episodes 30000 --seed 300000 --greedy-only --reorder-mask \
       --out-json tools/rl_d512_rolemat_v3_leg3_750m_last_30000.json
     ```
   - **Step 0A — Install Isolated Pre-Built v2 Wheel (ONLY AFTER `task-16504` and Stage 0 exit!):**
     ```bash
     pip install --force-reinstall --no-deps /tmp/az_sim_wheels/antezero_sim-*.whl
     ```
   - **Stage 1 — Matched Detached Critic Refit + `<4s/g` Hybrid Search Ceiling Check (`~2.5–3h`, Target: `80–83%+` @ `<4s/g`):**
     ```bash
     python -m tools.train_detached_critic \
       --weights training/weights/rl_d512_rolemat_v3_leg3_750m/ckpt.pt \
       --out training/weights/critic_detached_leg3_v1/best.pt \
       --cache training/weights/critic_detached_leg3_v1/cache.pt \
       --n-bu 2500 --bu-worlds 16 --n-games 2400 --n-pairs 600 --pair-worlds 16 \
     && python -m tools.bench_critic_mc \
       --weights training/weights/rl_d512_rolemat_v3_leg3_750m/ckpt.pt \
       --critic-weights training/weights/critic_detached_leg3_v1/best.pt \
       --num-states 200 --worlds 16 --out-json tools/bench_critic_leg3_v1.json \
     && python -m training.reinforcement.eval \
       --weights training/weights/rl_d512_rolemat_v3_leg3_750m/ckpt.pt \
       --critic-weights training/weights/critic_detached_leg3_v1/best.pt \
       --critic-blend 0.5 --critic-lcb-beta 0.5 \
       --episodes 1000 --seed 300000 --greedy-only --reorder-mask --compile \
       --macro-vine-search --macro-search-max-ante 8 --macro-search-full-ante 7 \
       --macro-search-arms 5 --macro-search-stage1-worlds 8 --macro-search-worlds 32 \
       --macro-search-horizon-antes 1 --macro-search-ent-thresh 0.70 \
       --macro-search-min-margin 0.03 --macro-search-se-mult 1.0 --macro-search-max-per-game 12 \
       --proposer-weights training/weights/bc_bu_macro_v2/best.pt \
       --combat-vine-search --combat-vine-max-ante 3 --combat-vine-worlds 16 --combat-vine-only-hard \
       --search-batch-games 128 --out-json tools/stage1_hybrid_search_leg3_1000.json
     ```
   - **Stage 2 — Leg 4 Pilot (`90m` Gate, `25M` steps: `joker_filters` v2 + `--joker-filter-direct` + `T=128` / `gae=0.99` + Capped Annealed `mech_bonus` `0.005 -> 0`, `B_max=0.03`) -> Full `750M` Leg 4 (Target: `79–82%+` Raw Greedy):**
     ```bash
     python -m training.reinforcement \
       --name d512_rolemat_v4_leg4_pilot \
       --weights training/weights/rl_d512_rolemat_v3_leg3_750m/ckpt.pt \
       --anchor-weights training/weights/rl_d512_rolemat_v3_leg3_750m/ckpt.pt \
       --preset d512 --ent-enc rolemat --multi-glob-tokens --deck-seal-tokens \
       --joker-filters --joker-filter-direct --unblock-joker-filters-prob 0.06 --rc-skip-gate \
       --pwin-mode --reward-blind 0 --reward-blind-end 0 \
       --critic-type hl_gauss_pwin --aux-heads --aux-version 2 \
       --stake-only 8 --num-envs 512 --num-steps 128 --gae-lambda 0.99 --env-threads 16 \
       --minibatch-size 4096 --microbatch-size 2048 --epochs 1 \
       --vf-coef 0.166667 --lr 2.4e-6 --lr-floor 1.2e-6 --lr-decay-updates 382 \
       --target-kl 0.0012 --kl-start 2000 \
       --ent-coef 0.0003 --ent-coef-max 0.0010 --ent-target 0.30 --ent-target-end 0.25 --ent-target-anneal-updates 382 --ent-start 20 \
       --anchor-kl-coef 0.006 --anchor-kl-end 0.004 --anchor-kl-anneal-updates 382 \
       --pool-cache-dir training/weights/mechanic_start_pool --start-frac 0.08 --start-frac-end 0.08 \
       --mech-bonus-coef 0.005 --mech-bonus-anneal-updates 2500 --mech-bonus-ep-cap 0.03 \
       --critic-warmup-updates 0 --total-steps 25000000 \
       --eval-every 200 --eval-episodes 300 --eval-seed 200000 --save-every 100 \
       --seed 5 --async-collect --compile
     ```
     - **Pilot Go/No-Go Gates (`10,000g` fresh `seed=300000` + `probe_mechanics.py`):** (a) WR holds within `±0.8pp` of Leg 3 final (no shaping regression), (b) `T=128` SPS `>= 3,600` (else fall back to `E=1024, T=128, mb=8192` or `E=1024, T=64` if >25% slower), (c) `act_jfilter_share` stays `>= 0.003` with non-zero per-joker differentiation (`DNA`/`Trading`/`SixthSense` rising while unneeded filters drop), and (d) `mech_dna`/`mech_rc`/`mech_dag`/`mech_trd`/`mech_six` trend upward cleanly. Once cleared, launch full `750M` Leg 4 (`~11,445` updates; `mech_bonus` hits `0.0` at `u=2,500`, leaving final `~78%` pure `{0,1}` Gold Stake win).
   - **Stage 3 — Gated Scaled ExIt (Conditional):** Only trigger if Stage 1 Hybrid Search beats Leg 3/4 greedy by `>= +4pp` AND Leg 4 raw RL slows below `+1pp / 300M`. Requires high override volume (`>= 15k–25k` games) or on-policy search-assisted RL rather than repeating small-N `3k`-game single-pass distillation.
   - **Stage 4 — Deck-Routed Hard-Deck Specialists (`b_black`, `b_green`, `b_plasma`, `b_nebula`, `b_anaglyph`) & Mod Footprint Consolidation:**
     - **Human Preference (Deferred Branching):** Keep all 15 decks **coupled in a single unified model** while the main policy is still actively improving. Do **not** branch off a `b_black` (or other per-deck) specialist prematurely — splitting early forces doubling (or multiplying) every subsequent training run forever. Only split off independent per-deck specialists (`b_black`, `b_green`, `b_plasma`, `b_nebula`, etc.) once the user is mostly happy with the unified model's overall level.
     - Train targeted specialists from that finalized unified checkpoint (`--decks b_black`, etc., now clean of pool pollution via `curriculum.py`), verify combined 15-deck WR via `eval.py --deck-weights "b_black=...,b_plasma=...,b_nebula=...,b_anaglyph=..."`, and once specialists unlock `+5–15pp` on lagging decks, consolidate back into 1 unified model via MOPD (`online_distill.py --teacher-map`) or compact per-deck adapters so the final "game overview" mod stays lightweight (`~300MB` rather than `1.5GB+`).

---

### 4.20 Stage 1 Search Ceiling, Stage 2 Pilot Diagnosis, Surgical Mechanic Warm-Start (`v1–v6`), & PPO Retention Verification (`01/01/2027`)

1. **Stage 1 — Matched Detached Critic + `<4s/g` Hybrid Search Ceiling (`rl_d512_rolemat_v3_leg3_750m/ckpt.pt`) — ✅ `80.50%` @ `3.36s/g`:**
   - **Detached Critic (`training/weights/critic_detached_leg3_v1/best.pt`, [bench_critic_leg3_v1.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/bench_critic_leg3_v1.json)):** `LCB RMSE=0.1201`, `R²=0.7935` (`on_policy=0.1056`, `off_policy=0.1391`, `bu_pool_b=0.1480`), `pairwise_acc=75.0%`.
   - **`1,000g` Paired Hybrid Search (`seed=300000`, [stage1_hybrid_search_leg3_1000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/stage1_hybrid_search_leg3_1000.json)):** Greedy `77.00%` → **Search `80.50%` `[77.93%..82.84%]`** (`+3.50pp` paired, `+5.21pp` vs `100k` raw), `mean_ante=8.17`, **`3.36s/game`** (under the `<5s/g` target; `b_blue 94.03%`, `b_magic 91.04%`, `b_black 50.75%`).

2. **Stage 2 — Non-Warmstarted Leg 4 Pilot (`rl_d512_rolemat_v4_leg4_pilot`, `25M` steps, `u=382`, `mech_bonus_coef=0.005`) — ❌ FAILED MECHANIC WAKE-UP GATES:**
   - **`10,000g` fresh (`seed=300000`, [stage2_leg4_pilot_10000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/stage2_leg4_pilot_10000.json)):** `75.13%` (`b_black 43.18%`, `b_blue 90.70%`), `3,928 sps`.
   - **Mechanic failure ([probe_mechanics_leg4_pilot.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/probe_mechanics_leg4_pilot.json)):** `act_jfilter_share` decayed `0.00498 → 0.00192` (`greedy=0.0%` on all 9 probed filter jokers); `mech_dna` (`0.38 → 0.08`/upd), `mech_six` (`0.60 → 0.22`/upd), `mech_trd` (`1.40 → 0.90`/upd) all declined while `mech_rc` stalled (`4.58`/upd) due to sample starvation (~145 total DNA triggers across 25M steps) and flat `verb_head[9]` initialization.

3. **Solver + BU-Guided Surgical Mechanic Warm-Start ([warmstart_mechanics.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/warmstart_mechanics.py), `v1 → v6`) — ✅ SOLVED ZERO-DRIFT WAKE-UP:**
   - Built reusable `bfloat16` dataset cache (`training/weights/warmstart_mechanics_v1/dataset.pt`: `13,802` train across 18 target-joker categories from all 496 BU VODs + batched zero-peeking Rust solver resamples, `1,527` deterministic run-level BU-Val, `131,072` non-target on-policy anchor transitions). *(Fixed `float16` overflow on Ante 6–8 `blind.chips > 65,504`, `Location.BLIND`/`PACK` enums, `scalars[18]/[19]` boss indices, pre-action hydration, and `int32` `pick_masks`.)*
   - **Controlled Iterative Ablation (`v1 → v6`):**
     - `v1` (Muon `lr=3e-5`, `anch_kl=3.0`, full 48M): `71.89%` (`10k`, `-3.40pp`); paired 1,500g forensics proved `-2.57pp` drift on zero-target games (`a_kl=0.0223`) + 2:1 `neg:s1` skew pinning greedy triggers at `0–5%`.
     - `v2` (AdamW `lr=1.5e-5`, `8x` head LR on `verb+rc+pick+rm`, `anch_kl=40`, split `s1/s2`): `a_kl=0.00236` (`act_eq=98.67%`), yet `70.40%` (`1.5k`) — fidelity check caught **`disc_pk_eq=63.17%`** and `play_pk_eq=86.23%` (`66` `RustMaskGate` flips) from `8x` LR on `pick_*`/`rust_mask` + anchor pick loss diluted 8× across non-combat shop states.
     - `v3` (restricted `8x` LR to `verb_head` + `rc_skip_gate`, added dedicated 256-sample combat-only `RustMaskGate` MSE + undiluted `PickLoop` anchor): `disc_pk_eq` jumped `63.17% → 95.34%`, `play_pk_eq` `86.23% → 97.90%` (`3` flips), `full_eq=97.46%`, WR recovered `+2.33pp` (`72.73%` `1.5k`).
     - `v4` (`--heads-only`: froze all 48.29M backbone/`PickLoop`/`RustMaskGate`/`Critic` params, trained ONLY `verb_head[9]` + `rc_skip_gate` = 1,026 effective scalars in 91s): **`shop_eq=100.00%`, `play_pk_eq=100.00%`, `disc_pk_eq=100.00%`, `full_eq=99.61%`**, WR jumped to `74.00%` (`1.5k`), `j_blackboard/j_card_sharp/j_shoot_the_moon = 0.00%` spurious clicks, `j_dna` WR `+11.0pp` (`69.0% → 80.0%`), `RedCard` skips `11.2×`.
     - `v5` (rebalanced `obelisk/rtb/square` down): `73.59%` (`10k`). **Exact 1,024-seed paired forensics** exposed that `JF:j_ride_the_bus` caused `-13` of `-19` net losses (forcing non-face plays on late face-card survival hands, whereas Leg 3 already wins `85.9%` natively with Ride the Bus), and `AdamW(weight_decay=1e-4)` decayed frozen `verb_head[:9]` (`-3` net).
     - **`v6` (`training/weights/warmstart_mechanics_v6/best.pt`, `--heads-only`, `wd=0.0` + `torch.equal(verb_head[:9])` assert, excluded `rtb_pos`) — ✅ PASSED:**
       - **`10,000g` fresh (`seed=300000`, [warmstart_mechanics_v6_10000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/warmstart_mechanics_v6_10000.json)):** **`74.61%` `[73.75%..75.45%]`** (overlaps Leg 3's `75.29%` CI; `b_blue 89.66%`, `b_ghost 84.41%`, `b_zodiac 82.73%`, `b_magic 82.16%`).
       - **Probe ([probe_mechanics_warmstart_v6.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/probe_mechanics_warmstart_v6.json)):** `j_dna 92.5%` greedy (`p=62.2%`), `j_trading 77.5%` (`p=54.0%`), `j_sixth_sense 60.0%` (`p=59.5%`), `j_obelisk 45.0%` (`p=45.4%`), `RedCard 33.3%` (`max=99.7%`, `7.3×` live skips), while `j_blackboard/j_trousers/j_card_sharp/j_ride_the_bus = 0.0%` greedy.

4. **PPO Retention Check Pilot (`rl_d512_rolemat_v4_ws_pilot`, `20.05M` steps, `u=306`, `1h 32m`, `3,524–3,583 sps`) — ✅ RETENTION & TRAJECTORY VERIFIED:**
   - Initialized AND anchored to `warmstart_mechanics_v6/best.pt` (`--unblock-joker-filters-prob 0.0`, `--critic-warmup-updates 0`, `--pool-cache-dir training/weights/mechanic_start_pool --start-frac 0.12->0.10`, `--mech-bonus-coef 0.003`, `--anchor-kl-coef 0.008->0.004`).
   - **On-policy learning trajectory (`metrics.csv`):** `win_fresh` climbed monotonically `65.68% (u11–60) → 67.21% (u121–180) → 68.14% (u247–306)`, peaking at **`69.3%` (`A7.45`)** at `u=306` (**`+2.3pp` above Leg 3's 625M-step peak of `67.0%`**); 300g `Eval Greedy` hit `76.00%` (`u=300`) and `Eval Sampled` hit `76.00%` (`u=306`).
   - **Official `10,000g` fresh (`seed=300000`, [v4_ws_pilot_10000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/v4_ws_pilot_10000.json)):** **`74.31%` `[73.44%..75.16%]`** (`mean_ante=7.75`, `blinds=21.21`, **`b_yellow 90.85%`**, **`b_abandoned 79.16%`**, **`b_checkered 78.41%`**, `b_black 39.58%`).
   - **Verified PPO Mechanic Retention ([probe_mechanics_v4_ws_pilot.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/probe_mechanics_v4_ws_pilot.json) vs Stage 2 pilot):**
     - `RedCard`: **`35.0%` greedy** (`max=99.9%`, ZERO decay — rose from `33.3%`), live `mech_rc = 35.12`/upd (**`7.7×` Stage 2's `4.58`/upd**, rebounding upward in Late).
     - `j_dna`: `p_mean = 24.3%` (`10.0%` greedy, `25.8%` sampled — **`44×` Leg 3**, **`8×` Stage 2**), live `mech_dna = 0.67`/upd (**`8.4×` Stage 2's `0.08`/upd**, rebounding upward from `0.53` in Mid).
     - `j_trading`: `p_mean = 19.7%` (`5.0%` greedy, `20.5%` sampled — **`103×` Leg 3**, **`7.2×` Stage 2**), live `mech_trd = 4.55`/upd (**`5.1×` Stage 2's `0.90`/upd**).
     - `j_sixth_sense`: `p_mean = 27.5%` (`20.0%` greedy, `28.0%` sampled — **`248×` Leg 3**), live `mech_six = 1.03`/upd (**`4.7×` Stage 2's `0.22`/upd**, rock-solid stable).
     - `j_obelisk`: `p_mean = 11.3%` (**`38×` Leg 3**); `j_ceremonial`: `mech_dag = 2.88`/upd.
     - Non-targets cleanly suppressed by PPO: `j_blackboard 0.40%`, `j_card_sharp 0.53%`, `j_trousers 1.00%`, `j_ride_the_bus 1.10%` (`0.0%` greedy on all 4 — **`25×–69×` clean separation**).

5. **Ready-to-Launch Full `750M`-Step Leg 4 Command (`rl_d512_rolemat_v4_leg4_750m`, ~`58h`, Target: `78–81%+` Raw Greedy with Active Underused Jokers):**
   - *(Superseded by §4.21 below, which adds the full 14-bit outlier-joker suite + `luch_sell_gate` + `v7b` warm-start + `v4_ws7_pilot`.)*

### 4.21 Full Outlier-Joker Suite (`v3` Rust Wheel), `warmstart_mechanics_v7 -> v7b`, & `v4_ws7_pilot` Retention Verification (`01/02/2027`)

1. **Engine & Model Upgrades (`v3` release wheel, `79/79` Rust tests passed, `OBS_SIZE=9487` unchanged):**
   - **`joker_filters.rs`:** Added exact zero-turn filters for `TodoList` (`HighCard` locked to `1..1`), `Runner` (`Straight|StraightFlush`), `Superposition` (consumable room + visible non-debuffed Ace), `Faceless` (`>= 3` faces → `disc_filter(3, 5, faces)`), `HitTheRoad` (Jacks discard), and `Castle` (`castle_suit` discard). *(Excluded `Joker::Burnt` — no `ht_mask` in `FilterMode::Discard` and Leg 2 already hits Burnt `0.628/r` natively.)*
   - **`discard_preview.rs` & `tactical_preview.rs`:** Lit up `discard_card_ev[:, 3]` (`want_discard`) for `HitTheRoad`, `Castle`, and `Faceless` (preserving `want_keep` protections); added `Wee` to `kicker_sensitive` and `play_scaling_bonus` tie-breaks for `Wee` + `Square`.
   - **`shop_preview.rs`:** Added `Ceremonial` carry protection & cheap fodder placement checks in `BlindSelect` with `protected_cerem_or_fodder` guard so `seen_mul && is_add` never contradicts Dagger carry protection.
   - **14-bit `u16` `mech_flags` (`balatro/mod.rs`, `py/src/balatro.rs`, `collector.py`):** Widened `mech_flags` from `u8` (5 bits) to `u16` (14 bits: `DNA, RC, DAG, TRD, SIX, SQ, FACE, TODO, RUN, HTR, CAS, WEE, LUCH, BP`). Capped bonus `_MECH_BIT_CAPS = [5,5,5,5,3,5,5,5,5,5,5,5,2,5]` (`--mech-bonus-ep-cap 0.03`).
   - **`luch_sell_gate` (`policy.py`, `io.py`, `optim.py`, `train.py`):** Added 513-param `nn.Linear(d, 1)` active-boss `Luchador` sell gate (Adam-routed, zero-initialized weight, `p0=0.15`, bit-for-bit identity on non-Luchador/non-boss rows; verified by `test_luch_sell_gate_adam_and_identity`).
   - **`mechanic_start_pool` (`tools/build_mechanic_pool.py`):** Rebuilt to `6,337` entries (`3,876` unique, `0` invalid) across all 22 target jokers + `4oak_lvl4plus` + `anaglyph_2plus_dbl` (`220–320` per bucket).

2. **Zero-Shot `v3` Wheel Check & `warmstart_mechanics_v7 -> v7b` ([warmstart_mechanics.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/warmstart_mechanics.py)):**
   - **Zero-shot `v3` wheel check ([leg3_v3wheel_zeroshot_1024.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/leg3_v3wheel_zeroshot_1024.json), `1,024` paired seeds, `joker_filters=True`, `jf_clicks=0`):** **`78.03% [75.49%..80.56%]` (`799/1,024`, `ante=7.90`)** — zero regression from `discard_preview`/`tactical_preview` upgrades.
   - **Data-extraction fixes before `v7`:** Added `allow_discard_subset=True` (`Faceless`/`HitTheRoad`/`Castle`), `allow_hc_shrink=True` (`TodoList(HighCard)`), `REORDER_JOKERS` guard (never label copier reorders negative), and active-boss `luchador_keep` contrast (`luchador_sell=111`, `luchador_keep=81`).
   - **`v7` (`--heads-only`, `600` steps, `a_kl=0.00047`):** Woke every target joker (`j_dna 100%`, `j_trading 90%`, `j_faceless 81.2%`, `j_castle 72.5%`, `j_hit_the_road 68.4%`, `j_superposition 68.4%`, `j_todo_list 67.5%`, `j_sixth_sense 60%`, `j_runner 55%`, `RedCard 40%`, `Luchador 75%`), **but exact `1,024`-seed paired forensics** showed **`-2.73pp` (`gain=9, reg=37, net=-28`)** with **`j_todo_list` alone causing `reg=31, gain=3, net=-28` (`84%` of all regressions)** by trapping survival hands into forced weak plays (`JOKER_FRONT` has no cancel button).
   - **`v7b` (`training/weights/warmstart_mechanics_v7b/best.pt`, dialed down already-native `todo/castle/runner/square/obelisk` positives + raised negatives) — ✅ PASSED:**
     - `1,024`-seed paired vs `leg3_v3` ([paired_leg3_vs_ws_v7b_1024.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/paired_leg3_vs_ws_v7b_1024.json)): **`-0.49pp`** (`77.54%` vs `78.03%`, `gain=3, reg=8, net=-5, McNemar_z=-1.51`); `j_todo_list` dropped `reg=31 → 2` (`jf=274 → 0`); zero jokers exceeded `net=-3`.
     - Official **`10,000g` fresh (`seed=300000`, [warmstart_mechanics_v7b_10000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/warmstart_mechanics_v7b_10000.json)):** **`75.11% [74.25%..75.95%]`**, `mean_ante=7.80`, `blinds=21.32`, **`b_black=43.63%`** (`+1.87pp` vs Leg 3 `100k`), `b_blue=90.25%`, `b_yellow=87.56%` (passed `>= 74.6%` gate; `+0.50pp` over `v6`).
     - Probe ([probe_mechanics_warmstart_v7b.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/probe_mechanics_warmstart_v7b.json)): `j_dna 97.5%`, `j_trading 85.0%`, `j_hit_the_road 63.2%`, `j_faceless 62.5%`, `j_sixth_sense 60.0%`, `RedCard 36.7%`, `Luchador 75.0%` greedy; soft-explorable `j_superposition 33.2%`, `j_obelisk 26.8%`, `j_runner 17.0%`, `j_todo_list 12.5%`, `j_castle 11.5%`, `j_square 11.0%` sampled; non-targets `0.0%` (`j_ride_the_bus 5.0%`).

3. **PPO Retention Pilot (`rl_d512_rolemat_v4_ws7_pilot`, `20.05M` steps, `u=306`, `2h 36m`, avg `2,228 sps`, range `1,647–3,408`) — ✅ NEW ALL-TIME BEST RAW GREEDY:**
   - **On-policy `metrics.csv` trends (Early `u11–60` → Mid `u121–180` → Late `u247–306`):**
     - `win_fresh`: **`65.1% → 67.0% → 68.5%`** (peak **`69.35%`, `A7.46`** at `u=306`, **`+2.35pp` above Leg 3's 625M peak!**)
     - `win_pool`: **`66.4% → 68.6% → 69.8%`** | `ent`: `0.523 → 0.529 → 0.533` | `anchor_kl`: `0.0201 → 0.0283 → 0.0419` | `kl`: `0.0002` | `illegal=0, dead_ends=0`.
     - **Live 14-bit `mech_*` totals over `20.05M` steps (avg/upd Early → Mid → Late):**
       - `mech_cas=73,017` (`221.2 → 244.5 → 246.0`) | `mech_todo=19,973` (`66.2 → 64.8 → 62.3`) | `mech_sq=12,896` (`56.0 → 40.1 → 39.2`) | `mech_run=11,215` (`38.1 → 33.2 → 38.0`)
       - `mech_rc=7,355` (`23.1 → 26.4 → 24.7`) | `mech_luch=5,917` (`20.4 → 18.5 → 20.0`) | `mech_bp=4,140` (`15.3 → 12.1 → 12.1`) | `mech_htr=2,712` (`9.8 → 9.7 → 8.7`)
       - `mech_wee=1,810` (`7.0 → 5.4 → 5.0`) | `mech_trd=1,673` (`9.2 → 4.9 → 2.8`) | `mech_face=1,575` (`8.5 → 4.5 → 3.4`) | `mech_dag=715` (`2.6 → 2.5 → 2.1`)
       - `mech_six=326` (`1.5 → 1.3 → 0.7`) | `mech_dna=150` (`0.74 → 0.57 → 0.40`).
   - **Official `10,000g` fresh Gold Stake (`seed=300000`, [v4_ws7_pilot_10000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/v4_ws7_pilot_10000.json)):** **`75.35% [74.50%..76.18%]`**, `mean_ante=7.80`, `blinds=21.29` (**new all-time high** raw greedy, `+1.04pp` vs `v4_ws_pilot`; `b_plasma 72.82% (+6.00pp)`, `b_nebula 66.87% (+3.30pp)`, `b_anaglyph 73.42% (+2.25pp)`, `b_erratic 71.92% (+2.25pp)`, `b_green 78.71% (+1.65pp)`, `b_black 41.08%`).
   - **Post-pilot Probe ([probe_mechanics_v4_ws7_pilot.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/probe_mechanics_v4_ws7_pilot.json)):**
     - `j_dna`: `20.0%` greedy, `p_mean=29.1%` (`29.5%` samp) | `j_sixth_sense`: `20.0%` greedy, `p_mean=26.3%` (`28.0%` samp) | `j_trading`: `12.5%` greedy, `p_mean=22.1%` (`22.8%` samp)
     - `j_faceless`: `3.1%` greedy, `p_mean=16.0%` (`17.8%` samp) | `j_hit_the_road`: `p_mean=11.4%` (`13.2%` samp) | `j_superposition`: `p_mean=6.7%` | `j_obelisk`: `p_mean=4.5%`
     - `RedCard SKIP_PACK`: `26.7%` greedy, `p_mean=30.6%` (`max=99.7%`) | `Luchador BOSS_SELL`: **`75.0%` greedy, `p_mean=64.3%`**
     - Non-targets crushed: `j_blackboard 0.56%`, `j_trousers 0.68%`, `j_card_sharp 0.70%`, `j_ride_the_bus 1.96%` (`0.0%` greedy on all 4 — **`42×–52×` separation vs `j_dna`!**).
   - **`3,000g` Exact Paired Activation Audit (`seed=300000`, [paired_3000_leg3_ws7b_pilot.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/paired_3000_leg3_ws7b_pilot.json)):**

| Model | Win Rate (`n=3,000`) | Mean Ante | `jf_clicks` | `mech_rc` | `mech_sq` | `mech_run` | `mech_cas` | `mech_bp` | `mech_todo` | `mech_face` | `mech_htr` | `mech_wee` | `mech_luch` | `mech_trd/six/dag` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `leg3_v3` | `76.33%` (`2,290`) | `7.81` | `0` | `29` | `244` | `518` | `3,967` | `248` | `863` | `17` | `96` | `18` | `339` | `0 / 0 / 0` |
| `ws_v7b` | `75.63%` (`2,269`, `-0.70pp`) | `7.78` | `528` | `188` | `299` | `524` | `3,953` | `245` | `878` | `59` | `104` | `18` | `342` | `30 / 9 / 0` |
| **`v4_ws7_pilot`** | **`76.47%` (`2,294`, `+0.13pp`, `net=+4`)** | **`7.84`** | **`26`** | **`161`** | **`297`** | **`553`** | **`4,229`** | **`343`** | **`885`** | **`18`** | `85` | **`20`** | `302` | **`1 / 1 / 1`** |

   - **Key finding:** PPO eliminated `97%` of `ws_v7b`'s spurious `j_ride_the_bus` clicks (`219 → 6`, which caused `-10` of `ws_v7b`'s `-21` net losses!) while yielding `j_dna +9`, `j_trousers +9`, `j_superposition +7`, `j_runner +5`, `j_sixth_sense +4`, `j_hit_the_road +3`, `j_red_card +2`, `j_ceremonial +2`.

4. **Finalized Ready-to-Launch Full `750M`-Step Leg 4 Command (`rl_d512_rolemat_v4_leg4_750m`):**
   - *(Superseded by §4.22 below, which eliminates the `-2.0` `d_h` trunk drift on Tier 2 filter jokers via `v4` pruned 7-outlier filters + per-joker `jf_joker_bias` + compact `||verb_head[9]||`.)*

### 4.22 Eliminating the `-2.0` Trunk-Drift Bottleneck (`v4` Wheel, `jf_joker_bias`, `warmstart_mechanics_v8`, & `v4_ws8_pilot`) (`01/02/2027`)

1. **Exact Root-Cause Diagnosis of `v4_ws7_pilot` Tier 2 Decay:**
   - Exact logit-shift decomposition (`warmstart_mechanics_v7b → v4_ws7_pilot`) proved that `verb_head[9].bias` barely moved (`-0.0017`) and `verb_head[9].weight` had `cos=0.9999`, yet **every filter joker dropped by `-1.90` to `-2.26` logits** — **`78%` (`d_h = -1.65`) came from the 12-layer Muon Transformer trunk shifting all joker embeddings `h_joker` along `-verb_head[9].weight`!**
   - **Cause:** `~90%` of `JOKER_FRONT` legal masks came from 12 common/already-native jokers (`RideTheBus`, `Blackboard`, `CardSharp`, `Trousers`, `Half`, `Baron`, `ShootTheMoon`, `ReservedParking`, `Square`, `TodoList`, `Runner`, `Castle`) where PPO pushed negative gradients through an oversized `||verb_head[9].weight|| = 1.63` into the shared Muon trunk, dragging rare outliers (`DNA`, `Trading Card`, `Sixth Sense`, `Faceless`, `Hit the Road`, `Superposition`, `Obelisk`) down by `-2.0` logits.

2. **3-Part Architectural & Engine Fix (`v4` Release Wheel, `79+66` Rust tests passed, `OBS_SIZE=9487` unchanged):**
   - **Pruned [joker_filters.rs](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/reinforcement/antezero_sim_rs/sim/src/balatro/joker_filters.rs) to ONLY the 7 true outlier jokers:** `Dna`, `Trading`, `SixthSense`, `Faceless`, `HitTheRoad`, `Superposition`, `Obelisk`. *(Removed the 12 native/trap jokers — `Castle`/`Square`/`Runner`/`TodoList`/`Wee` already improved natively via `v3` `discard_preview` + `tactical_preview`.)*
   - **Added per-joker `jf_joker_bias` (`nn.Embedding(N_CENTER+1, 1)`, zero-init, Adam-routed)** in [policy.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/models/policy.py), [io.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/models/io.py), and [optim.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/training/models/optim.py), so each filter joker has an independent threshold with zero cross-joker interference and zero backprop into `h_joker`.
   - **Compact `verb_head[9]` L2 (`0.05 * ||w_9||²`) in `--heads-only` [warmstart_mechanics.py](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/warmstart_mechanics.py):** Reduced `||verb_head.weight[9]||` by **`3.55×`** (`1.6326 → 0.4603`) while `jf_joker_bias` absorbed per-joker baselines cleanly (`j_dna +0.47`, `j_sixth_sense +0.50`, `j_hit_the_road +0.17`, `j_obelisk -0.55`).

3. **`warmstart_mechanics_v8/best.pt` Validation — ✅ NEW RECORD ZERO-SHOT WARM-START:**
   - **Exact `1,024`-seed paired vs `leg3_v4` ([paired_leg3_vs_ws_v8_1024.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/paired_leg3_vs_ws_v8_1024.json)):** **`-0.20pp`** (`78.03%` vs `78.22%`, `ante=7.90`, `gain=1, reg=3, net=-2, McNemar_z=-1.00`), **`0` spurious non-target clicks**.
   - **Official `10,000g` fresh Gold Stake (`seed=300000`, [warmstart_mechanics_v8_10000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/warmstart_mechanics_v8_10000.json)):** **`75.91% [75.06%..76.74%]`**, `mean_ante=7.82`, `blinds=21.36` (**`+0.80pp` above `v7b`, `+0.62pp` above Leg 3 `100k`**; `b_abandoned 79.46%`, `b_red 79.46%`, `b_painted 78.68%`, `b_plasma 70.57%`, `b_black 43.18%`).
   - **Probe ([probe_mechanics_warmstart_v8.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/probe_mechanics_warmstart_v8.json)):** `j_dna 100%`, `j_trading 90%`, `j_hit_the_road 78.9%`, `j_superposition 68.4%`, `j_faceless 62.5%`, `j_sixth_sense 60.0%`, `j_obelisk 17.5%`, `RedCard 30.0%`, `Luchador 75.0%`.

4. **Apples-to-Apples `20M`-Step `T=128` PPO Retention Pilot (`rl_d512_rolemat_v4_ws8_pilot`, `u=306`) — ✅ `55×` LESS DRIFT, `97%` GREEDY FILTER RETENTION:**
   - **Exact trunk-drift reduction (`v8 → v4_ws8_pilot`):** `d_h` collapsed **`-1.65 → -0.03` (`55×` reduction)**; `d_tot` collapsed **`-2.05 → -0.17` (`12×` reduction)**.
   - **Post-20M probe ([probe_mechanics_v4_ws8_pilot.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/probe_mechanics_v4_ws8_pilot.json)):** `j_dna 97.5%` greedy (`p=60.6%`), `j_trading 87.5%` (`p=50.6%`), `j_hit_the_road 73.7%` (`p=50.1%`), `j_sixth_sense 60.0%` (`p=59.2%`), `j_faceless 53.1%` (`p=49.2%`), `j_superposition 52.6%` (`p=44.6%`), `j_obelisk 12.5%` (`p=31.8%`), `RedCard 23.3%`, `Luchador 75.0%` (`p=57.7%`).
   - **Early → Mid → Late `metrics.csv` trends:** `mech_trd 9.80 → 10.17 → 9.08` (`2,834` total, `3.2×` `v4_ws7_pilot` Late), `mech_six 1.96 → 2.35 → 2.25` (`714` total, `3.2×`), `mech_face 14.72 → 13.08 → 10.15` (`3,637` total, `3.0×`), `mech_dna 0.56 → 0.97 → 0.63` (`199` total, `1.6×`), `mech_htr 12.22 → 10.37 → 10.92` (`3,320` total), `mech_cas 249 → 261` (`80,319`), `mech_todo 59 → 65` (`19,008`), `mech_sq 27 → 29` (`8,347`), `mech_bp 11.8 → 13.7` (`4,124`), `mech_luch 21.0` (`6,375`), `mech_rc 23.1 → 19.6` (`6,336`); `act_jfilter_share` rock steady at `0.0008 → 0.0008 → 0.0006`.
   - **Official `10,000g` fresh Gold Stake (`seed=300000`, [v4_ws8_pilot_10000.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/v4_ws8_pilot_10000.json)):** **`75.57% [74.72%..76.40%]`**, `mean_ante=7.82`, `blinds=21.41`, **`b_black=45.73%`** (`+3.97pp` vs Leg 3 `100k`, `+4.65pp` vs `v4_ws7_pilot`!), `b_red=80.66%`, `b_blue=89.21%`, `b_yellow=88.16%`, `b_zodiac=82.58%`, `b_checkered=79.31%`.
   - **`3,000g` Exact Paired Activation Audit (`seed=300000`, [paired_3000_leg3_ws8_pilot.json](file:///c:/Users/thatp/OneDrive/Documents/CS/Personal/balatroEngine/tools/paired_3000_leg3_ws8_pilot.json)):**

| Model | Win Rate (`n=3,000`) | `jf_clicks` (non-tgt) | `mech_trd` | `mech_six` | `mech_face` | `mech_dna` (`jf`) | `mech_htr` (`jf`) | `jf[sup/ob]` | `mech_rc` | `mech_cas` | `mech_todo` | `mech_luch` | `mech_bp` |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `leg3_v4` | `76.33%` (`2,290`) | `0` (`0`) | `0` | `0` | `16` | `0` (`0`) | `95` (`0`) | `0 / 0` | `26` | `3,957` | `859` | `342` | `249` |
| `v4_ws7_pilot` (pre-fix) | `76.47%` (`2,294`) | `26` (`7`) | `1` | `1` | `18` | `0` (`1`) | `85` (`4`) | `0 / 0` | `161` | `4,229` | `885` | `302` | `343` |
| `ws_v8` | `76.13%` (`2,284`) | `387` (`0`) | `39` | `45` | `175` | `2` (`16`) | `106` (`26`) | `34 / 48` | `186` | `4,014` | `853` | `344` | `265` |
| **`v4_ws8_pilot` (post-fix)** | **`76.20%` (`2,286`)** | **`375` (`0`)** | **`56`** | **`31`** | **`154`** | **`2` (`23`)** | **`107` (`24`)** | **`33 / 54`** | **`165`** | **`4,321`** | **`886`** | **`338`** | **`267`** |

   - **PPO *grew* live greedy `j_trading` (`39 → 56` triggers, `47 → 66` clicks, `net=+5`), `j_dna` (`16 → 23` clicks, `net=+4`), `j_obelisk` (`48 → 54`), while `j_todo_list (+12)`, `j_superposition (+8)`, `j_runner (+7)`, `j_hit_the_road (+5)`, `j_castle (+3)`, `j_luchador (+3)` all turned winrate-positive on exact paired seeds.**

5. **Finalized Ready-to-Launch Full `750M`-Step Leg 4 Command (`rl_d512_rolemat_v4_leg4_750m`):**
   ```bash
   python -m training.reinforcement \
     --name d512_rolemat_v4_leg4_750m \
     --weights training/weights/rl_d512_rolemat_v4_ws8_pilot/ckpt.pt \
     --anchor-weights training/weights/warmstart_mechanics_v8/best.pt \
     --preset d512 --ent-enc rolemat --multi-glob-tokens --deck-seal-tokens \
     --critic-type hl_gauss_pwin --aux-heads --aux-version 2 --aux-coef 0.25 \
     --critic-warmup-updates 0 --vf-coef 0.166667 \
     --pwin-mode --reward-blind 0 --reward-blind-end 0 --reward-win 1.0 --reward-lose 0.0 \
     --dr-grpo-adv-scale 0.35 --gamma 1.0 --gae-lambda 0.99 \
     --num-envs 512 --num-steps 128 --env-threads 16 --minibatch-size 4096 --microbatch-size 2048 \
     --stake-only 8 \
     --pool-cache-dir training/weights/mechanic_start_pool \
     --start-frac 0.10 --start-frac-end 0.04 --start-frac-anneal-updates 11000 --pool-b-frac 0.15 \
     --joker-filters --joker-filter-direct --rc-skip-gate --luch-sell-gate --unblock-joker-filters-prob 0.0 \
     --mech-bonus-coef 0.003 --mech-bonus-anneal-updates 2500 --mech-bonus-ep-cap 0.03 \
     --lr 2.4e-6 --lr-floor 8e-7 --lr-decay-updates 11000 --kl-start 2000 \
     --anchor-kl-coef 0.006 --anchor-kl-end 0.0015 --anchor-kl-anneal-updates 11000 \
     --ent-coef 0.0003 --ent-start 20 --ent-target 0.30 --ent-target-end 0.24 --ent-target-anneal-updates 11000 --ent-coef-max 0.001 \
     --total-steps 750000000 --eval-every 500 --eval-episodes 300 --eval-seed 200000 --save-every 250 \
     --seed 11 --compile --async-collect
   ```

6. **Queued Post-Leg-4 / Leg 5 Clean Isolated Ablations (Keep Out of Leg 4 for Experimental Hygiene):**
   - **Frontier Seed Mining + Search-Solved Hard Seeds (ExIt/CRN):** Mine `10–70%` stochastic WR frontier seeds (especially `b_black`/`b_nebula`/`b_plasma` Ante 1–3) + distill hybrid-search wins on Leg 4 losses.
   - **Ante-Scheduled Entropy:** Higher entropy in Ante 1–3 (`~1.5×`) with tapered low floor (`~0.15–0.25×` or low-temp sampling, decoupled from global `ent_target` controller) in Ante 7–8 to cut late-Ante stochastic blunders without killing Ante 8 Boss adaptation.
   - **Ceremonial Dagger Full Fix (if Leg 4 `shop_preview` carry-protection + `mech_dag` isn't sufficient):** Add `+2 × sell_cost` permanent Mult fodder valuation to `shop_preview.rs` `item_feats` when holding active Dagger with a free slot + one-click `BlindSelect` placement (or `REORDER_JOKERS`-only LoRA without touching combat `PickLoop`).
   - **Deck-Routed Specialists (`b_black`, `b_nebula`, `b_plasma`)** & **Pre-First-Shop Voucher Obs Leak Fix** (cleanest at a fresh obs/checkpoint boundary).
