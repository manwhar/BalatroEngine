# Scraped Trajectory & Quarantine Audit Report

- **Available trajectories**: 472 (`output\prod\trajectories`)
- **Audited representative sample**: 160 runs (15 distinct decks)
- **Total action steps inspected**: 69,305
- **Quarantined (`corrupted=True`)**: 11,377 (16.42%)
- **Marked clean (`corrupted=False`)**: 57,928 (83.58%)
- **Rust `antezero_sim` accepted BC steps**: 54,042 (+ 3,886 skipped non-decision/forced = **100.00%** of clean steps)
- **False-clean (Python invariant violations)**: 190 (0.33% of clean steps)
- **False-clean (Rust `antezero_sim` rejected)**: 0 (0.00% of clean steps)
- **`RunTrajectory.get_state(k)` vs linear `apply_delta` mismatches** (across 20 full runs x 6 checkpoints): **0**

## Quarantine & Legality Pipeline Safeguard
- Every step rejected by `encode_step` or `StartPool.add_state_json` is automatically excluded by `training/behavior_clone/dataset.py` and `training/sim/pool_builder.py`, so **0% of false-clean or illegal states enter BC training or RL seeded starts**.

## Top Rust Simulator Rejection Reasons on `corrupted=False` Steps

| Count | Reason |
|---|---|

## Top Python Invariant Flags on `corrupted=False` Steps

| Count | Invariant |
|---|---|
| 189 | `inv:negative_money_overflow` |
| 1 | `inv:duplicate_hand_card_ids` |

## Breakdown by Deck

| Deck | Runs | Clean Steps | Quarantine% | Sim Accepted (BC) | False-Clean Sim% |
|---|---|---|---|---|---|
| `Abandoned Deck` | 9 | 3,197 | 19.0% | 2,983 | 0.00% |
| `Anaglyph Deck` | 8 | 2,491 | 18.8% | 2,328 | 0.00% |
| `Black Deck` | 14 | 4,640 | 10.8% | 4,274 | 0.00% |
| `Blue Deck` | 9 | 2,781 | 28.7% | 2,590 | 0.00% |
| `Checkered Deck` | 5 | 1,933 | 9.5% | 1,812 | 0.00% |
| `Erratic Deck` | 13 | 4,863 | 18.1% | 4,553 | 0.00% |
| `Ghost Deck` | 23 | 7,819 | 19.2% | 7,274 | 0.00% |
| `Green Deck` | 2 | 857 | 3.8% | 809 | 0.00% |
| `Magic Deck` | 10 | 3,273 | 34.5% | 3,089 | 0.00% |
| `Nebula Deck` | 5 | 1,773 | 8.3% | 1,642 | 0.00% |
| `Painted Deck` | 17 | 6,286 | 7.3% | 5,849 | 0.00% |
| `Plasma Deck` | 7 | 2,593 | 4.2% | 2,370 | 0.00% |
| `Red Deck` | 6 | 2,149 | 15.7% | 2,011 | 0.00% |
| `Yellow Deck` | 11 | 4,316 | 9.6% | 4,024 | 0.00% |
| `Zodiac Deck` | 21 | 8,957 | 17.1% | 8,434 | 0.00% |
