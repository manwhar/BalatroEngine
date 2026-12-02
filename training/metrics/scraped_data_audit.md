# Scraped Trajectory & Quarantine Audit Report

- **Available trajectories**: 458 (`output\prod\trajectories`)
- **Audited representative sample**: 160 runs (15 distinct decks)
- **Total action steps inspected**: 68,175
- **Quarantined (`corrupted=True`)**: 10,632 (15.60%)
- **Marked clean (`corrupted=False`)**: 57,543 (84.40%)
- **Rust `antezero_sim` accepted BC steps**: 52,417 (+ 3,848 skipped non-decision/forced = **97.78%** of clean steps)
- **False-clean (Python invariant violations)**: 215 (0.37% of clean steps)
- **False-clean (Rust `antezero_sim` rejected)**: 1,278 (2.22% of clean steps)
- **`RunTrajectory.get_state(k)` vs linear `apply_delta` mismatches** (across 20 full runs x 6 checkpoints): **0**

## Quarantine & Legality Pipeline Safeguard
- Every step rejected by `encode_step` or `StartPool.add_state_json` is automatically excluded by `training/behavior_clone/dataset.py` and `training/sim/pool_builder.py`, so **0% of false-clean or illegal states enter BC training or RL seeded starts**.

## Top Rust Simulator Rejection Reasons on `corrupted=False` Steps

| Count | Reason |
|---|---|
| 615 | `unmatched_consumable_targets` |
| 252 | `illegal_action:Skip Pack(40)` |
| 37 | `illegal_action:Buy Card(8)` |
| 35 | `illegal_action:Use In Pack(33)` |
| 34 | `illegal_action:Open Pack(28)` |
| 31 | `illegal_action:Use Consumable(72)` |
| 28 | `illegal_action:Use In Pack(32)` |
| 26 | `illegal_action:Use Consumable(71)` |
| 21 | `illegal_action:Open Pack(29)` |
| 19 | `illegal_action:Buy Card(9)` |
| 16 | `illegal_action:Redeem Voucher(24)` |
| 16 | `illegal_picks:USE_CONS_1([])` |
| 15 | `unmatched_hand_cards` |
| 13 | `illegal_picks:USE_CONS_0([])` |
| 12 | `illegal_action:Use In Pack(34)` |
| 11 | `illegal_action:Use In Pack(35)` |
| 10 | `illegal_action:Use Consumable(73)` |
| 8 | `illegal_picks:PLAY([4, 5, 6, 7])` |
| 7 | `illegal_action:Reroll Shop(7)` |
| 7 | `illegal_action:Discard(1)` |

## Top Python Invariant Flags on `corrupted=False` Steps

| Count | Invariant |
|---|---|
| 151 | `inv:wrong_location_pack:shop` |
| 43 | `inv:negative_money_overflow` |
| 13 | `inv:wrong_location_shop:pack` |
| 7 | `inv:discard_with_0_discards` |
| 1 | `inv:duplicate_hand_card_ids` |

## Breakdown by Deck

| Deck | Runs | Clean Steps | Quarantine% | Sim Accepted (BC) | False-Clean Sim% |
|---|---|---|---|---|---|
| `Abandoned Deck` | 7 | 2,307 | 21.3% | 2,086 | 2.43% |
| `Anaglyph Deck` | 8 | 3,209 | 4.8% | 2,936 | 2.15% |
| `Black Deck` | 22 | 7,684 | 18.2% | 7,001 | 2.10% |
| `Blue Deck` | 8 | 3,148 | 4.3% | 2,868 | 2.13% |
| `Checkered Deck` | 3 | 1,142 | 9.5% | 1,041 | 2.19% |
| `Erratic Deck` | 11 | 4,057 | 17.4% | 3,737 | 1.92% |
| `Ghost Deck` | 28 | 10,234 | 14.7% | 9,300 | 2.28% |
| `Green Deck` | 4 | 1,275 | 13.0% | 1,159 | 2.27% |
| `Magic Deck` | 12 | 3,317 | 43.4% | 3,049 | 2.41% |
| `Nebula Deck` | 5 | 1,769 | 4.3% | 1,591 | 3.11% |
| `Painted Deck` | 12 | 4,342 | 10.5% | 3,968 | 1.73% |
| `Plasma Deck` | 8 | 2,852 | 6.5% | 2,546 | 2.38% |
| `Red Deck` | 7 | 2,571 | 12.0% | 2,339 | 2.57% |
| `Yellow Deck` | 10 | 3,594 | 4.9% | 3,241 | 2.87% |
| `Zodiac Deck` | 15 | 6,042 | 16.5% | 5,555 | 1.87% |
