NOTE: this document is imported from **another project**. These notes are not mine; they are simply here for research.

# AnteZero Architecture Ablations Audit

Concise ledger of model-architecture and representation ablations on `antezero` (through run `136e`, Dec 2026). All **greedy Gold eval** numbers are unselected 8,010-game evaluations across all 15 decks (`rl_eval` / in-loop eval) at matched update counts unless noted as training win% (`train`). Single-seed greedy Gold eval noise is ~1.0–1.5 pts.

---

## 1. Current Adopted Architecture

Mainline defaults (`scaling-defaults` / `129*` / `132*` / `135*` / `136*`):
- **Backbone:** Pre-norm Entity Transformer (`FastEncoder`, bf16, `torch.compile`, `len_buckets=4`), **1 shared readout token** (`readout_tokens=1`). Standard scales: **`d192 × 6L × 6H`** (~4.2M params, ~29k sps on 5070 Ti; specialists & fast ablations), **`d384 × 8L × 12H`** (~16.5M, ~12.6k sps; box flagship), **`d512 × 12L × 16H`** (~39M, ~13k sps on 5090; ceiling).
- **Entity & Obs Encoders:**
  - `emb_fix=true`: embedding tables rescaled to trunk std (~0.02) + dedicated Adam group (`eps=1e-8`).
  - `ent_enc=rolemat` + `ent_role_fix=true` + `ent_delta_wd=0.0` + `ent_id_dropout=0.0`: declarative spec encoder (`ρ(Σ W_role · concept) + δ_id`) over 415 entities in 12 families, sharing card tables (suit/rank/enh/edition/seal/hand) and initialized from text-phrase embeddings (`concept_text_384.pt` / `text_embeddings_{d}_v2.pt`, off-by-one `row = id + 1` fixed).
  - `deck_seal_tokens=true`: 4 summary tokens for remaining Gold/Red/Blue/Purple seals.
  - Raw card/global numerics via linear + `symlog` (`num_enc=linear`; no periodic/PLE encodings, no `pair_bias`, no `val_res`).
- **Action & Card-Pick Heads:**
  - Pointer-style factored heads: `verb_head` over card tokens + `glob_head` over readout (no residual `policy_mlp`, no `action_head=tokens`).
  - `joker_filters=true` (`joker_filter_sels=512`, `joker_filter_gate_bias=-4.0`, `is_triggerable` obs): two-level gated `TRIGGER_JOKER_i` actions intersecting play/discard/use masks (AND semantics).
  - **Fast `PickLoop`** (`pick_pair_exact`, `pick_lookahead`, `pick_chosen_emb`, `pick_set_attn`, `pick_step_key`, `pick_init_fix` all `true`) with exact algebraic speedups (`64cde8f`: incremental lookahead, `≤4`-slot `set_attn`, direct `step_key` matmul, running `P` accum).
- **Value Head / Critic:**
  - **Shared trunk** (no separate critic or critic stream), **HL-Gauss categorical value head** (`value_bins=64`, grid-matched `49`/`51`/`101`/`128` for custom reward ranges), fixed `vf_coef=0.166667` (`log_rational` LR).
  - During reward/stake annealing (`anneal=true`, `anneal_src_split=deckfix`): one shared value MLP (`v[0], v[1]`) feeding **thin per-reward HL-Gauss heads** (`best_score`, `deckfix`, always-on `0/1 win`) trained on every game so the `0/1` critic is warm at `α=1`.

---

## 2. What Worked (Clear Lift — Adopted)

| Change | Run(s) vs Baseline | Lift (Matched Update) | Why |
|---|---|---|---|
| **HL-Gauss value head** (`value_bins=64` vs MSE) | `109c` vs `109a` (d192 L6)<br>`110` vs `106` (d384 L8) | `109c`: **+2.89 pts** greedy @ u2k (10.90% vs 8.01%, ante 5.42 vs 5.24)<br>`110`: u2k greedy 18.68% (u2.5k train 18.48% vs `106` u2k train 11.40% / u5k 18.53%) | Bounded cross-entropy gradients eliminate MSE's 4–6× value/policy grad domination across wide return scales. |
| **Multi-head shared value readout** (`value_aux` + `anneal_src_split`) | `120a`/`129*` vs `117e` hard switch | Smooth `α→1` transition with zero value-loss spike (vs `117e` hard-switch spike); negligible overhead | Keeping an always-on `0/1` head trained from u1 avoids cold-start critic shock when shaping anneals out. |
| **Joker-trigger filters** (`joker_filters=1`, `gate_bias=-4.0`) | `111c` vs `111b` (d512 L4, exact A/B) | **+2.99 pts** greedy @ u4k (26.54% vs 23.55%, ante 6.10 vs 5.95); +1.57 @ u2k, +2.21 @ u3k; -2% sps | Moves exact combinatorial joker-condition filtering into the action mask instead of forcing attention to rediscover it. |
| **Embedding scale & Adam eps fix** (`emb_fix=1`) | `127a` vs `125a` (d192 L6) | **+1.58 pts** greedy @ u5k (18.03% vs 16.45%, ante 4.87 vs 4.81); **+3.26 pts** @ u4k; 0% sps cost | Raw std≈1 tables + `eps=1e-5` moved embeddings ~30× slower than trunk weights (1.6% drift); rescaling + `eps=1e-8` unlocks learning. |
| **Semantic entity encoder** (`ent_enc=rolemat` + `ent_role_fix=1`, `ent_delta_wd=0`, `ent_id_dropout=0`) | `127h`/`127o` (2 seeds) vs `127a` (d192 L6)<br>`127h` vs `127g` (no role_fix, `wd=0.1`) | **+3.30 pts** greedy @ u5k (21.50%/21.15%, mean 21.33% vs 18.03%; ante 5.18/5.15 vs 4.87); **+4.88 pts** vs `125a`; -3% sps<br>`127h` vs `127g`: **+1.43 pts** @ u3k (15.21% vs 13.78%) | Injects structured 415-entity semantics via shared card tables while `ent_role_fix` (0.02-scaled roles) + `delta_wd=0` let roles and per-ID residuals move in lockstep. |
| **Full init-fixed `PickLoop`** (`pair_exact`, `lookahead`, `chosen_emb`, `set_attn`, `step_key`, `init_fix`) + `64cde8f` speedups | `127n` vs `127h`/`127o` (d192 L6)<br>`127l` vs `127k` | `127n`: **+3.16 pts** greedy @ u5k (24.49% vs 21.33% mean; ante 5.29 vs 5.17)<br>`127l`: **+3.95 pts** @ u5k (24.17% vs 20.22%)<br>`64cde8f`: `pick_cards` **2.31× faster** (+8.5% e2e sps, 26.7k → 28.9k) | Explicit hand-combo lookahead, exact pair features, and chosen-set attention let the sequential card picker evaluate 5-card plays accurately; zero-init preserves initial policy. |
| **Co-scaled width + depth** (`d_model` × `layers` × `heads`) | `129h`→`129g`→`129f`→`129e`→`129c`→`129` (20k, `log_rational`); `101b`→`104`→`106` | **+20.86 pts** greedy @ u20k from `d96 L4` (32.61%) to `d512 L12` (53.47%, peak 53.83% @ u19k); steep gains through `d384 L8` (52.86%), diminishing past `d384` | Joint width+depth scaling compounds relational capacity across hand/joker/shop tokens; see ladder below. |

### Scaling Ladder (`129*` series, identical `127n` arch + `log_rational` LR, greedy Gold eval)

| Run | Shape (`d × L × H`) | u5k win% | u10k win% | u20k win% | u20k ante | Steady sps (GPU) |
|---|---|---:|---:|---:|---:|---|
| `129h` | `96 × 4 × 3` | 14.81% | 22.01% | 32.61% | 5.65 | 41.3k (5070 Ti) |
| `129g` | `128 × 4 × 4` | 16.44% | 27.13% | 37.65% | 5.96 | 40.5k (5070 Ti) |
| `129f` | `160 × 5 × 5` | 22.18% | 34.83% | 42.68% | 6.21 | 34.0k (5070 Ti) |
| `129e` | `192 × 6 × 6` | 23.52% | 35.58% | 46.39% | 6.31 | 29.4k (5070 Ti) |
| `129d` | `256 × 6 × 8` | 23.28% | — (u7k: 29.16% vs `129e` 29.20%) | — | — | 23.7k (5070 Ti; stopped u7,968) |
| `129c` | `384 × 8 × 12` | 26.98% | 42.30% | 52.86% | 6.64 | 12.6k (5070 Ti) |
| `128b`* | `448 × 10 × 14` | 29.80% | 39.28% | — | — | 19.1k (5090; *exp LR, 10k run) |
| `129` | `512 × 12 × 16` | 32.32% | 44.73% | **53.47%** (u19k 53.83%) | 6.75 | 13.0k (5090) |

*(Note: `129i` `d288 L6 H9` stopped at u1,363; `129j` `d192 L9 H6` had 0 updates logged. Earlier `blinds`/MSE ladder `101b` d256 L6 → `104` d384 L6 → `106` d384 L8 showed same direction: u10k train win 19.40% → 21.40% → 23.10%.)*

---

## 3. Mixed / Inconclusive / Situational

| Change | Run(s) | Observed Result | Caveat |
|---|---|---|---|
| **Per-joker MLP experts** (`joker_experts=mlp`, `joker_mlp_dim=192` / `128`) | `109d`/`109f` vs `109c` (d192 L6); `109j` vs `109g` (d128 L10) | At d192: **+1.27 pts** pooled u4k–6k greedy (20.79% vs 19.52%, ~3 SE; u6k 22.75% vs 21.26%). At d128 (`109j`): **-0.93 pts** @ u1k (3.11% vs 4.04%), stopped u1,231. | Costs -17–19% sps and +50M+ params; doesn't act like a backbone width step and was superseded by `ent_enc=rolemat` (which gave +3.3 pts at -3% sps). |
| **Alternative entity encoders** (`xfmr`, `deepsets`, `sum`) | `127e` (`xfmr`), `127d` (`deepsets`), `127f` (`sum`) vs `127h`/`127a` (d192 L6) | Greedy @ u5k: `xfmr` **21.60%** (ante 5.05) ≈ `rolemat` 21.50% (ante 5.18); `deepsets` **19.46%** (+1.43 vs `127a`, -1.87 vs `rolemat`); `sum` clipped u3k at 14.31% (vs `rolemat` 15.21%). | `xfmr` matched `rolemat` win% with slightly lower ante, more params (895k vs 667k), and -3% lower sps; `rolemat` chosen as simpler Pareto winner. |
| **Money PLE in trunk inputs** (`money_ple=1`, $5 brackets) | `131b` vs `129e` (d192 L6) | Greedy @ u2k–u5k: **+0.81 pts** @ u5k (24.33% vs 23.52%, ante 5.25 vs 5.19; +1.08 @ u2k, +0.40 @ u4k); ~0% sps cost. | Stopped at u5,837; delta sits inside single-seed noise (~1–1.5 pts). Needs u10k + multi-seed check before adopting. |
| **Text embeddings v2 init** (`embed_from=text_embeddings_*_v2.pt`) | `110c`/`110d` (no init) vs `110b` (d384 L8); CPU spec probe | Early-arc u1–100 ante identical (3.006 / 2.986 vs 2.977, within 0.02 noise); CPU probe beats graph pretraining (CompGCN/DistMult/RotatE: 0.39–0.41 vs 0.23–0.35 held-out field acc). | No matched long RL on/off A/B recorded; retained as cheap default init (and phrase init for `rolemat`). |
| **`deck_seal_tokens=1`** (4 seal summary tokens) | Bundled into `109a`+, `111*`, `114`, `129*` | Adopted in mainline with negligible cost (+4 tokens). | Never A/B-tested in isolation in RL; exact standalone lift unknown. |
| **Width-only bump without depth** (`d256 L6` vs `d192 L6`) | `129d` vs `129e` | Greedy u5k **23.28% vs 23.52%** (-0.24), u7k **29.16% vs 29.20%** (-0.04); stopped u7,968 (-19% sps). | Single seed, but suggests depth (`L6→L7/L8`) is needed alongside width to pay off. |
| **Implemented, never RL-tested** | `deck_hist`, `value_feats`/`value_mono`, `action_head=softmax` (Transformer), `mlstm`, `fp8`, `critic_expert` (`value_token`, `critic_privileged`) | No RL runs found locally or on `kspra-3080` (`117*`–`119` had `value_feats=false`, `value_mono=false`). Offline `critic_bench` v1 (40k games, overfit): stop-grad `B2`/`B2_add` (Brier 0.169/0.161) and `critic_privileged` `B3` (0.165) beat unfrozen `value_token`/`B1` (0.207/0.210, KL drift 1.36–1.43) but trailed frozen control (0.153). | Unverified in online RL (`critic_bench` v2 never completed); `deck_hist` (`antezero-deckhist`) remains an untested candidate. |

---

## 4. What Didn't Work (Neutral or Regressed — Dropped)

| Change | Run(s) vs Baseline | Delta (Matched Update) | Takeaway |
|---|---|---|---|
| **Flat SimBa ResNet / MLP backbones** (`model=resnet`/`mlp` + `deck_stats`) | `103` (40M), `103b` (2× LR), `103c` (12L, 107M) vs `101b` (d256 L6) | Train win @ u1k: **0.25% / 0.20% / 0.00%** vs **4.60%** (ante 4.14–4.33 vs 4.86), despite 1.9× sps (46.2k vs 24.8k) | Fixed-slot MLPs cannot bind variable card/joker sets; relational self-attention is essential. |
| **Recurrent backbone** (`backbone=gated_deltanet`) | `121a` vs `120a` (d384 L8) | **-3.49 pts** greedy @ u2k (7.63% vs 11.12%, ante 4.50 vs 4.57); **-37% slower** (8.4k vs 13.4k sps on 5070 Ti; FLA 1.5k sps) | Causal state compression hurts unordered table sets and runs slower than FlashAttention at short lengths (T≈25–35). |
| **`TabM` / `RealMLP` policy & value** (`model=tabm`) | `125e` vs `125a` (RL); Stage 4 Value Probe (390k games) | RL u1k greedy **0.12% vs 0.47%** (clipped u1k). Value Probe `win_bce`: TabM **0.3017–0.3027** vs d192 **0.2996** / d384 **0.2965** | Early 50k-game probe advantage vanished on 390k games (memorization artifact); poor RL actor. |
| **Wide-shallow Transformer** (`d512 L4 H16`) | `110j` vs `110b` (d384 L8 H12) | **-2.10 pts** @ u3k (21.82% vs 23.92%), **-1.37 pts** @ u4k (25.92% vs 27.29%), +5% sps | 4 layers starve multi-hop card/joker composition (confounded slightly by `embed_from=` off in `110j`). |
| **Explicit legal-action tokens** (`action_head=tokens` + attn + $ PLE) | `131` vs `129e` (d192 L6) | **-6.49 pts** greedy @ u10k (29.09% vs 35.58%, ante 5.47 vs 5.88); -3.66 @ u5k; -9% sps | Replacing dedicated per-action readout rows with a shared scorer degraded post-anneal policy precision. |
| **Residual policy head MLPs** (`policy_mlp=1`) | `131d` vs `129e` (d192 L6) | **-0.66 pts** greedy @ u10k (34.92% vs 35.58%, ante 5.91 vs 5.88); +0.36 @ u5k | Neutral within seed noise; linear readouts over trunk tokens are not a bottleneck. |
| **Entity ID dropout in PPO** (`ent_id_dropout=0.1`) | `127b`/`127c` vs `127a`/`127h` (d192 L6) | `127b`: **-1.36 pts** @ u5k (16.67% vs 18.03%); `127c`: **-2.33 pts** @ u4k (15.36% vs 17.69%) | Update-only dropout injects PPO ratio noise, spiking KL 1.5–3× and causing the KL controller to crush LR. |
| **Periodic numeric encoder** (`num_enc=periodic` / `periodic_clean`) | `127i` / `127j` vs `127h`/`127o` (d192 L6) | `127i` (double-symlog bug): **-3.61 pts** @ u2k (5.58% vs 9.19%, clipped). `127j` (clean): **-1.97 pts** @ u5k (19.36% vs 21.33%); -7% sps | Hurts RL even after fixing `round_ctx` double-symlog; linear + `symlog` is better and faster. |
| **Pairwise & entity-relation attn biases** (`pair_bias`, `rel_attr_bias`) | `127m`, `127k` vs `127h`/`127o`; `127l` vs `127n` | `pair_bias` (`127m`): **-2.24 pts** @ u5k (19.09% vs 21.33%). `+rel_attr_bias` (`127k`): **-1.11 pts** (20.22%). On PickLoop (`127l`): **-0.32 pts** (24.17% vs 24.49%) | Explicit attention biases hurt or wash out once `rolemat` + `PickLoop` are active; also slower (-4–6% sps). |
| **ResFormer value residual** (`val_res=1`) | `127s` vs `127n` (d192 L6) | **-1.37 pts** greedy @ u5k (23.12% vs 24.49%, ante 5.24 vs 5.29) | Modest offline Value Probe signal (`-0.0032~`, within 2 SD) did not transfer to RL. |
| **Small-arch bundle & partial PickLoop** (`125b`, `125c`) | `125b` (`periodic+pair+valres`) & `125c` (`+chosen_emb+set_attn`, no `init_fix`) vs `125a` | `125b`: **+0.02 pts** greedy @ u5k (16.47% vs 16.45%, -12% sps). `125c`: **-0.69 pts** vs `125b` (15.78% vs 16.47%) | Stage 1/2 probe-selected bundle washed out in RL; partial PickLoop without `init_fix` & exact lookahead regressed. |
| **Stage 4 micro-blocks** (`rmsnorm`, `swiglu`, `qknorm`, `film`, `tok_concat`, `H3_dh64`) | Stage 4 Value Probe (390k games, d192 L6) | Test `win_bce` deltas `-0.0033` to `-0.0002` vs `0.2996 ± 0.0015` (all within 2-SD noise band) | None cleared the 2-SD significance bar on clean 390k-game data; not promoted to RL. |
| **Separate critic & per-token critic stream** (`critic_separate`, `critic_stream`) | `120c` & `120b` vs `120a` (d384 L8 anneal) | `120b` (stream): **-0.18** @ u2k, **+0.65** @ u3k (19.49% vs 18.84%), **-17% sps**. `120c` (separate): **-0.81 pts** @ u5k (27.49% vs 28.30%), **-46% sps** | Shared trunk with HL-Gauss + `vf_coef=0.167` already eliminates actor/critic interference; decoupling pays huge FLOP tax for ~0 win lift. |
| **Multi-readout tokens** (`readout_tokens=6` split / `3` shared) | `109k` / `109l` vs `109g` (d128 L10) | `109k`: **+0.24 pts** @ u2k (8.59% vs 8.35%, ante 5.23 vs 5.26), -4% sps. `109l` stopped u1k | Readout token bandwidth is not the bottleneck at d128. |
| **Learned `TokenMoE`, `HeldMoE`, `LoRA`** (`joker_experts=moe\|held\|lora`) | `109h`/`109i`/`109m` vs `109g` (d128 L10); `109` (d192 L6) | `109h` (plain MoE): **+0.09 pts** @ u2k (8.44% vs 8.35%, -16% sps). `109i` stopped u1,254. `109m` (HeldMoE): **-57% sps**, stopped u775. `109` (LoRA): crashed u131 (-48% sps) | Sparse MoE routing overhead and fragmented per-joker updates do not beat dense scaling or semantic encoders. |
| **PopArt / extra value epoch / HLG grad-share ctl** (`gradsplit`) | `TODO.md` (u11.9k fine-tune); `109b` vs `109c`; `106f` vs `106b` (MSE) | PopArt: **-0.3 pts** (31.9% vs 32.2%). Extra value epoch: **-3.8 pts** (28.4% vs 32.2%, KL 0.0081). `share_ctl` w/ HLG (`109b`): **-2.06 pts** pooled u4k–6k (17.46% vs 19.52%). *(Under old MSE, `gradsplit` found 4–6× val/pol grads and `vf_coef=0.05` `106f` beat `0.5` `106b` by +3.31 pts train @ u14–15k.)* | HL-Gauss + fixed low `vf_coef` makes PopArt, value epochs, and online gradient-share controllers unnecessary or harmful. |
| **Neural arithmetic layers** (`calc`, `nalm`, `logspace`, `raw`) | `score_probe` offline bench (d128 L4, 4k steps) | All regressed MAE vs plain Transformer (**0.460–0.478** vs **0.434**); `raw` and `nalm_symlog` NaN'd on synth task | Standard GELU Transformer layers already approximate log-score arithmetic better and more stably. |

---

## 5. Key Architectural Lessons

1. **Fix optimization pathologies before adding complexity:** `emb_fix` (+1.58 pts), `ent_role_fix` + `ent_delta_wd=0` (+1.43 pts), and `pick_init_fix` (turning PickLoop from -0.69 pts to +3.16 pts) each unlocked more gain than any exotic layer swap—simply by ensuring embeddings, roles, and new residual heads start at trunk scale and move at matched relative Adam step sizes.
2. **Structured domain inductive biases beat generic micro-arch tweaks:** The four big wins—**HL-Gauss** (+2.9 pts), **`joker_filters`** (+3.0 pts), **`ent_enc=rolemat`** (+3.3 pts), and **exact `PickLoop`** (+3.2 pts)—all inject exact Balatro structure (bounded return distributions, rule-exact trigger masks, declarative entity semantics, combinatorial hand lookahead). Generic transformer tweaks (`periodic`, `pair_bias`, `val_res`, `policy_mlp`, `TokenMoE`, `readout_tokens`, `rmsnorm`/`swiglu`/`qknorm`) were uniformly neutral or negative in RL.
3. **Offline probe wins often fail to transfer to RL:** `TabM`, `num_periodic`, `pair_bias`, and `val_res` looked promising on 50k–100k supervised probes (partly due to game-level memorization and test-split selection), yet all underperformed or washed out in clean 1-change RL ablations. Always verify with matched single-variable RL runs (`ent_id_dropout` also proved why zero bundled defaults are mandatory).
4. **Keep the trunk shared once HL-Gauss tames value gradients:** Under MSE, value gradients dominated policy gradients 4–6× (`gradsplit`). Switching to HL-Gauss + fixed `vf_coef=0.167` (+ thin per-reward heads for annealing) solved interference at zero speed cost—making `critic_separate` (-46% sps), `critic_stream` (-17% sps), PopArt, and `share_ctl` dead weight.
5. **Co-scale Transformer width and depth; don't trade away full self-attention:** Unordered table sets strongly favor dense entity self-attention (`Transformer >> Gated DeltaNet >> ResNet/TabM`). Scaling width+depth smoothly lifts u20k Gold win from 32.6% (`d96 L4`) to 52.9% (`d384 L8`) and 53.5% (`d512 L12`), whereas shallow (`d512 L4`) or width-only (`d256 L6`) shapes underperform.
6. **Current bottleneck is exploration/strategy, not trunk representation:** With `d384 L8` (52.9%) nearly matching `d512 L12` (53.5%) at u20k—and both converging to Pair/High-Card local optima—the ceiling has shifted from network architecture to curriculum/specialist diversity (`132*`, `135*`–`136*`).
