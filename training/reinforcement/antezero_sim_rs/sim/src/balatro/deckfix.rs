//! Deck-fixing metrics: how far a run has reshaped its deck, over every
//! playing card it owns (draw pile, hand, played and discarded cards).
//!
//! Stone cards have no rank or suit, so they are one extra category in all
//! three entropies. Wild cards count under their printed suit.

use crate::data::Enhancement;
use crate::game::Game;

/// The deck-fixing metrics of a game.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct DeckMetrics {
	/// Shannon entropy (bits) of the ranks. A standard deck: `log2 13`.
	pub rank_entropy: f64,
	/// Shannon entropy (bits) of the suits. A standard deck: 2.
	pub suit_entropy: f64,
	/// Shannon entropy (bits) of the exact cards, rank and suit (the "idol"
	/// entropy). A standard deck: `log2 52`.
	pub idol_entropy: f64,
	/// The cards still undrawn at the round's last hand if every earlier
	/// hand and discard took 5 cards: `max(0, cards - hand size - 5 *
	/// (hands + discards - 1))`. Only meaningful at a round start, before
	/// anything is played or discarded.
	pub unreachable: f64,
	/// The number of playing cards.
	pub cards: usize,
}

fn entropy(counts: &[u32], n: u32) -> f64 {
	if n == 0 {
		return 0.0;
	}
	let n = f64::from(n);
	counts
		.iter()
		.filter(|&&c| c > 0)
		.map(|&c| {
			let p = f64::from(c) / n;
			-p * p.log2()
		})
		.sum()
}

/// The deck-fixing metrics of `g` now.
#[must_use]
pub fn deck_metrics(game: &Game) -> DeckMetrics {
	const STONE_RANK: usize = 13;
	const STONE_SUIT: usize = 4;
	const STONE_IDOL: usize = 52;
	let areas = &game.areas;
	let mut ranks = [0u32; 14];
	let mut suits = [0u32; 5];
	let mut idol = [0u32; 53];
	let mut n = 0u32;
	for card in areas
		.deck
		.iter()
		.chain(&areas.hand.cards)
		.chain(&areas.play)
		.chain(&areas.discard)
	{
		if card.enhancement == Enhancement::Stone {
			ranks[STONE_RANK] += 1;
			suits[STONE_SUIT] += 1;
			idol[STONE_IDOL] += 1;
		} else {
			let rank = card.rank as usize - 2;
			let suit = card.suit as usize;
			ranks[rank] += 1;
			suits[suit] += 1;
			idol[suit * 13 + rank] += 1;
		}
		n += 1;
	}
	let round = &game.round;
	let turns = (round.hands_left + round.hands_played + round.discards_left + round.discards_used
		- 1.0)
		.max(0.0);
	let reach = areas.hand.limit.limit + 5.0 * turns;
	DeckMetrics {
		rank_entropy: entropy(&ranks, n),
		suit_entropy: entropy(&suits, n),
		idol_entropy: entropy(&idol, n),
		unreachable: (f64::from(n) - reach).max(0.0),
		cards: n as usize,
	}
}
