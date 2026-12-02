"""Tests for `HandMasker` Four-Fingers Straight Flush card selection masks."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import torch

from training.models import hand_select as HS

STRAIGHT_FLUSH = 3


def _has_straight_flush(cards, need: int, sets: list[int]) -> bool:
    ranks = sum(1 << (r - 2) for r in {r for r, _ in cards if r})
    return any(sum((s >> q) & 1 for _, s in cards) >= need for q in range(4)) and any(
        (m & ranks) == m for m in sets
    )


def _completes(picked, rest, need: int, sets: list[int]) -> bool:
    return any(
        _has_straight_flush(picked + list(more), need, sets)
        for k in range(6 - len(picked))
        for more in combinations(rest, k)
    )


def test_straight_flush_picks_match_the_game_rule() -> None:
    """With Four Fingers the straight and flush take 4 cards each and need not share all 4 cards."""
    rng = np.random.default_rng(0)
    cases = []
    for _ in range(400):
        n = int(rng.integers(6, 10))
        ff, sc = int(rng.integers(2)), int(rng.random() < 0.25)
        lo_rank = int(rng.integers(2, 9))
        cards = []
        for _ in range(n):
            kind = rng.random()
            rank = 0 if kind < 0.05 else int(rng.integers(lo_rank, min(14, lo_rank + 5) + 1))
            suit = 0 if kind < 0.05 else 15 if kind < 0.1 else 1 << int(rng.choice(4, p=[0.75, 0.15, 0.05, 0.05]))
            cards.append((rank, suit))
        picked = [int(i) for i in rng.choice(n, int(rng.integers(0, 5)), replace=False)]
        cases.append((cards, ff, sc, picked))

    ctx = np.zeros((len(cases), 32), np.int64)
    chosen = torch.zeros(len(cases), HS.MAX_HAND, dtype=torch.bool)
    for b, (cards, ff, sc, picked) in enumerate(cases):
        ctx[b, : len(cards)] = [r | (s << 4) | (1 << 10) for r, s in cards]
        ctx[b, 24], ctx[b, 25], ctx[b, 28], ctx[b, 29] = len(cards), ff | (sc << 1), 1, 5
        chosen[b, picked] = True

    masker = HS.HandMasker(torch.from_numpy(ctx), torch.full((len(cases),), STRAIGHT_FLUSH), boss=True, ctx_host=ctx)
    card_ok, stop_ok = masker.card_stop(chosen)
    reached = 0
    for b, (cards, ff, sc, picked) in enumerate(cases):
        need, sets = 5 - ff, HS.straight_mins()[ff * 2 + sc]
        have = [cards[i] for i in picked]
        want = [
            i not in picked
            and len(picked) < 5
            and _completes(
                have + [cards[i]],
                [c for j, c in enumerate(cards) if j != i and j not in picked],
                need,
                sets,
            )
            for i in range(len(cards))
        ]
        assert card_ok[b, : len(cards)].tolist() == want, (cards, ff, sc, picked)
        assert not card_ok[b, len(cards) :].any()
        assert bool(stop_ok[b]) == (len(picked) >= 1 and _has_straight_flush(have, need, sets))
        reached += int(any(want))
    assert reached > 50


def test_split_four_fingers_straight_flush_can_be_picked() -> None:
    """Explicit A♠ K♠ Q♠ J♥ 9♠ split straight flush completes cleanly under HandMasker."""
    # Cards: [A♠, K♠, Q♠, J♥, 9♠, 2♣] -> A,K,Q,J is a 4-card straight; A♠,K♠,Q♠,9♠ is a 4-card flush.
    cards = [(14, 1), (13, 1), (12, 1), (11, 2), (9, 1), (2, 8)]
    ctx = np.zeros((1, 32), np.int64)
    ctx[0, : len(cards)] = [r | (s << 4) | (1 << 10) for r, s in cards]
    ctx[0, 24], ctx[0, 25], ctx[0, 28], ctx[0, 29] = len(cards), 1, 1, 5  # ff=1, lo=1, budget=5

    masker = HS.HandMasker(torch.from_numpy(ctx), torch.tensor([STRAIGHT_FLUSH]), boss=True, ctx_host=ctx)
    chosen = torch.zeros(1, HS.MAX_HAND, dtype=torch.bool)
    picks = []
    for _ in range(5):
        card_ok, stop_ok = masker.card_stop(chosen)
        if stop_ok[0]:
            break
        assert card_ok.any(), f"HandMasker stuck at picks={picks}"
        nxt = int(card_ok[0].nonzero()[0].item())
        picks.append(nxt)
        chosen[0, nxt] = True
    _, stop_ok = masker.card_stop(chosen)
    assert bool(stop_ok[0]) and len(picks) == 5
