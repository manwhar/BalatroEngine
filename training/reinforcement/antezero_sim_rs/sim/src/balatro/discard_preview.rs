//! Hypergeometric discard draw-odds, per-card discard utility, and missing
//! run-history observation group (`RUN_HISTORY_F = 32`).

use super::hand_eval::{MAX_HAND, core_ctx};
use super::ids::center_id;
use crate::card::{Kind, SuitTest};
use crate::data::{ALL_PLANETS, Center, Edition, Enhancement, HandType, Joker, Rank, Seal, Suit};
use crate::game::{Game, State};
use crate::num;
use crate::obs::unseen_pool;

/// Number of floats in `discard_preview` (`1 x 16`).
pub const DISCARD_CTX_F: usize = 16;
/// Number of floats per hand slot in `discard_card_ev` (`24 x 4`).
pub const DISCARD_CARD_F: usize = 4;
/// Number of floats in `run_history_ctx` (`1 x 32`).
pub const RUN_HISTORY_F: usize = 32;

/// Hypergeometric probability `P(X >= 1)` of drawing at least one of `n_outs`
/// target cards from a remaining pool of size `n_deck` when drawing `k_draw`.
#[inline]
pub(super) fn p_at_least_one(n_deck: usize, n_outs: usize, k_draw: usize) -> f64 {
	if n_deck == 0 || n_outs == 0 || k_draw == 0 {
		return 0.0;
	}
	if n_outs >= n_deck || k_draw > n_deck - n_outs {
		return 1.0;
	}
	let mut p_miss = 1.0f64;
	let non_outs = n_deck - n_outs;
	for i in 0..k_draw {
		p_miss *= num::float(non_outs - i) / num::float(n_deck - i);
	}
	(1.0 - p_miss).clamp(0.0, 1.0)
}

/// Generates candidate straight rank-bit windows (`bits 0..13` for ranks `2..=14`,
/// where bit 12 is Ace).
fn build_straight_windows(need: usize, shortcut: bool) -> Vec<u16> {
	let max_step = if shortcut { 2usize } else { 1usize };
	let mut out: Vec<u16> = Vec::new();
	fn dfs(
		prev: usize,
		rem: usize,
		mask: u16,
		max_step: usize,
		out: &mut Vec<u16>,
	) {
		if rem == 0 {
			out.push(mask);
			return;
		}
		for step in 1..=max_step {
			let nxt = prev + step;
			if nxt > 14 {
				break;
			}
			let bit = if nxt == 1 { 12 } else { nxt - 2 };
			dfs(nxt, rem - 1, mask | (1u16 << bit), max_step, out);
		}
	}
	for start in 1..=14 {
		let bit = if start == 1 { 12 } else { start - 2 };
		dfs(start, need - 1, 1u16 << bit, max_step, &mut out);
	}
	out.sort_unstable();
	out.dedup();
	out
}

/// Writes `discard_preview` (`16` floats) and `discard_card_ev` (`MAX_HAND x 4` floats).
pub(super) fn write_discard_preview(
	g: &Game,
	hide_face_down: bool,
	ctx_out: &mut [f32],
	card_out: &mut [f32],
) {
	ctx_out[..DISCARD_CTX_F].fill(0.0);
	card_out[..MAX_HAND * DISCARD_CARD_F].fill(0.0);

	if g.flow.state != State::SelectingHand
		|| g.round.discards_left <= 0.0
		|| g.areas.hand.cards.is_empty()
	{
		return;
	}

	let has_joker = |target: Joker| {
		g.areas
			.jokers
			.iter()
			.any(|j| !(hide_face_down && j.core.face_down) && !j.core.debuff && j.kind == Kind::Joker(target))
	};
	let smeared = has_joker(Joker::Smeared);
	let has_mail = has_joker(Joker::Mail);
	let has_baron = has_joker(Joker::Baron);
	let has_stm = has_joker(Joker::ShootTheMoon);
	let has_parking = has_joker(Joker::ReservedParking);
	let has_hit_road = has_joker(Joker::HitTheRoad);
	let has_castle = has_joker(Joker::Castle);
	let has_faceless = has_joker(Joker::Faceless);
	let pareidolia = g.areas.pareidolia();
	let mail_rank = g.round.mail_rank.rank;
	let core = core_ctx(g, hide_face_down);
	let need_flush = if core.ff { 4usize } else { 5usize };
	let need_straight = if core.ff { 4usize } else { 5usize };

	// Count remaining unseen pool for hypergeometric outs.
	let mut rem_deck = 0usize;
	let mut deck_suit_cnt = [0usize; 4];
	let mut deck_rank_cnt = [0usize; 13];
	let mut blue_seals = 0usize;
	let mut gold_cards = 0usize;
	let mut steel_cards = 0usize;
	let mut purple_seals = 0usize;
	let mut rebate_matches = 0usize;

	for c in unseen_pool(&g.areas) {
		rem_deck += 1;
		if !c.core.debuff {
			if c.seal == Some(Seal::Blue) {
				blue_seals += 1;
			}
			if c.seal == Some(Seal::Purple) {
				purple_seals += 1;
			}
			if c.enhancement == Enhancement::Gold {
				gold_cards += 1;
			}
			if c.enhancement == Enhancement::Steel {
				steel_cards += 1;
			}
		}
		if has_mail && !c.core.debuff && c.effective_rank() == Some(mail_rank) {
			rebate_matches += 1;
		}
		if !c.is_stone() {
			let ri = usize::from(c.rank.id() - 2);
			deck_rank_cnt[ri] += 1;
			for (si, &suit) in Suit::ALL.iter().enumerate() {
				if c.is_suit(suit, SuitTest::IgnoreDebuff, smeared) {
					deck_suit_cnt[si] += 1;
				}
			}
		}
	}

	// Count face-up hand cards by suit and rank.
	let nh = g.areas.hand.cards.len().min(MAX_HAND);
	let face_in_hand = g
		.areas
		.hand
		.cards
		.iter()
		.take(nh)
		.filter(|c| !(hide_face_down && c.core.face_down) && c.is_face(pareidolia))
		.count();
	let mut hand_suit_cnt = [0usize; 4];
	let mut hand_suit_chips = [0usize; 4];
	let mut hand_rank_cnt = [0usize; 13];
	let mut hand_rank_mask = 0u16;
	let mut purple_in_hand = 0usize;

	for c in g.areas.hand.cards.iter().take(nh) {
		if hide_face_down && c.core.face_down {
			continue;
		}
		if !c.core.debuff && c.seal == Some(Seal::Purple) {
			purple_in_hand += 1;
		}
		if !c.is_stone() {
			let ri = usize::from(c.rank.id() - 2);
			let rank_id = c.rank.id();
			let mut ch = if rank_id == 14 {
				11
			} else {
				usize::from(rank_id.min(10))
			};
			if c.enhancement == Enhancement::Bonus {
				ch += 30;
			}
			if c.core.edition == Some(Edition::Foil) {
				ch += 50;
			}
			hand_rank_cnt[ri] += 1;
			hand_rank_mask |= 1u16 << ri;
			for (si, &suit) in Suit::ALL.iter().enumerate() {
				if c.is_suit(suit, SuitTest::IgnoreDebuff, smeared) {
					hand_suit_cnt[si] += 1;
					hand_suit_chips[si] += ch;
				}
			}
		}
	}

	// Best flush target (maximize cards held, require live suit outs >= 4 when possible,
	// then prefer higher held-card chip sum + outs weighting).
	let mut best_suit_idx = 0usize;
	let mut best_suit_key = (0usize, 0usize, 0usize, 0usize);
	let mut best_suit_held = 0usize;
	let mut best_suit_outs = 0usize;
	for si in 0..4 {
		let held = hand_suit_cnt[si];
		let outs = deck_suit_cnt[si];
		let key = (held, usize::from(outs >= 4), hand_suit_chips[si] + outs * 6, outs);
		if key > best_suit_key {
			best_suit_key = key;
			best_suit_idx = si;
			best_suit_held = held;
			best_suit_outs = outs;
		}
	}
	let best_suit = Suit::ALL[best_suit_idx];
	let flush_need = need_flush.saturating_sub(best_suit_held);

	// Best rank target (+ second-best rank for Full House / Two Pair).
	let mut best_rank_idx = 0usize;
	let mut best_rank_held = 0usize;
	let mut best_rank_outs = 0usize;
	let mut second_rank_idx = 1usize;
	let mut second_rank_held = 0usize;
	for ri in 0..13 {
		let held = hand_rank_cnt[ri];
		let outs = deck_rank_cnt[ri];
		if (held, outs) > (best_rank_held, best_rank_outs) {
			second_rank_idx = best_rank_idx;
			second_rank_held = best_rank_held;
			best_rank_idx = ri;
			best_rank_held = held;
			best_rank_outs = outs;
		} else if (held, outs) > (second_rank_held, deck_rank_cnt[second_rank_idx]) {
			second_rank_idx = ri;
			second_rank_held = held;
		}
	}

	// Best straight draw window.
	let windows = build_straight_windows(need_straight, core.sc);
	let mut best_st_mask = 0u16;
	let mut best_st_held = 0usize;
	let mut best_st_missing = usize::MAX;
	let mut best_st_outs = 0usize;
	for w in windows {
		let held_m = w & hand_rank_mask;
		let miss_m = w & !hand_rank_mask;
		let held_n = held_m.count_ones() as usize;
		let miss_n = miss_m.count_ones() as usize;
		let mut outs = 0usize;
		let mut ok = true;
		for ri in 0..13 {
			if ((miss_m >> ri) & 1) != 0 {
				let c = deck_rank_cnt[ri];
				if c == 0 {
					ok = false;
				}
				outs += c;
			}
		}
		if (held_n, usize::from(ok), outs) > (best_st_held, usize::from(best_st_missing <= 1 && best_st_outs > 0), best_st_outs) {
			best_st_mask = w;
			best_st_held = held_n;
			best_st_missing = miss_n;
			best_st_outs = outs;
		}
	}

	// Compute 1-card and 5-card draw probabilities.
	let k5 = rem_deck.min(5);
	let k3 = rem_deck.min(3);
	let p_flush_1 = if flush_need == 0 {
		1.0
	} else if flush_need <= k5 {
		// Exact P(draw >=1 out) when 1 away; scaled draw-5 odds when 2+ away.
		if flush_need == 1 {
			p_at_least_one(rem_deck, best_suit_outs, k5)
		} else {
			let p_one = p_at_least_one(rem_deck, best_suit_outs, k5);
			p_one.powi(i32::try_from(flush_need).unwrap_or(5))
		}
	} else {
		0.0
	};

	let p_straight_1 = if best_st_missing == 0 {
		1.0
	} else if best_st_missing <= k5 {
		if best_st_missing == 1 {
			p_at_least_one(rem_deck, best_st_outs, k5)
		} else {
			p_at_least_one(rem_deck, best_st_outs, k5).powi(i32::try_from(best_st_missing).unwrap_or(5))
		}
	} else {
		0.0
	};

	let four_need = 4usize.saturating_sub(best_rank_held);
	let p_4oak_1 = if four_need == 0 {
		1.0
	} else if four_need == 1 {
		p_at_least_one(rem_deck, best_rank_outs, k5)
	} else if four_need <= k5 && best_rank_outs >= four_need {
		p_at_least_one(rem_deck, best_rank_outs, k5).powi(i32::try_from(four_need).unwrap_or(4))
	} else {
		0.0
	};

	let fh_outs = if best_rank_held >= 3 && second_rank_held >= 2 {
		rem_deck.max(1)
	} else if best_rank_held >= 3 && second_rank_held == 1 {
		deck_rank_cnt[second_rank_idx]
	} else if best_rank_held == 2 && second_rank_held == 2 {
		best_rank_outs + deck_rank_cnt[second_rank_idx]
	} else {
		0
	};
	let p_fh_1 = if best_rank_held >= 3 && second_rank_held >= 2 {
		1.0
	} else {
		p_at_least_one(rem_deck, fh_outs, k5)
	};

	ctx_out[0] = 1.0;
	ctx_out[1] = num::feat((num::float(rem_deck) / 52.0).clamp(0.0, 3.0));
	ctx_out[2] = num::feat(p_flush_1);
	ctx_out[3] = num::feat(p_straight_1);
	ctx_out[4] = num::feat(p_4oak_1);
	ctx_out[5] = num::feat(p_fh_1);
	ctx_out[6] = num::feat(p_at_least_one(rem_deck, blue_seals, k3));
	ctx_out[7] = num::feat(p_at_least_one(rem_deck, gold_cards, k3));
	ctx_out[8] = num::feat(p_at_least_one(rem_deck, steel_cards, k3));
	ctx_out[9] = num::feat(p_at_least_one(rem_deck, purple_seals, k3));
	ctx_out[10] = num::feat(p_at_least_one(rem_deck, rebate_matches, k3));
	ctx_out[11] = num::feat((num::float(best_suit_held) / 5.0).clamp(0.0, 2.0));
	ctx_out[12] = num::feat((num::float(best_rank_held) / 4.0).clamp(0.0, 2.0));
	ctx_out[13] = if rem_deck > 0 {
		num::feat((num::float(best_suit_outs) / num::float(rem_deck)).clamp(0.0, 1.0))
	} else {
		0.0
	};
	ctx_out[14] = if rem_deck > 0 {
		num::feat((num::float(best_rank_outs) / num::float(rem_deck)).clamp(0.0, 1.0))
	} else {
		0.0
	};
	ctx_out[15] = num::feat((num::float(purple_in_hand) / 5.0).clamp(0.0, 2.0));

	for (i, c) in g.areas.hand.cards.iter().enumerate().take(nh) {
		if hide_face_down && c.core.face_down {
			continue;
		}
		let row = &mut card_out[i * DISCARD_CARD_F..(i + 1) * DISCARD_CARD_F];
		if !c.is_stone() {
			let ri = usize::from(c.rank.id() - 2);
			if c.is_suit(best_suit, SuitTest::IgnoreDebuff, smeared) {
				row[0] = 1.0;
			}
			if ((best_st_mask >> ri) & 1) != 0 {
				row[1] = 1.0;
			}
			if ri == best_rank_idx || (second_rank_held >= 2 && ri == second_rank_idx) {
				row[2] = 1.0;
			}
		}
		let want_discard = !c.core.debuff
			&& (c.seal == Some(Seal::Purple)
				|| (has_mail && c.effective_rank() == Some(mail_rank))
				|| (has_hit_road && !c.is_stone() && c.rank == Rank::Jack)
				|| (has_castle && c.is_suit(g.round.castle_suit, SuitTest::Scoring, smeared))
				|| (has_faceless && face_in_hand >= 3 && c.is_face(pareidolia)));
		let want_keep = !c.core.debuff
			&& (c.seal == Some(Seal::Blue)
				|| c.enhancement == Enhancement::Gold
				|| c.enhancement == Enhancement::Steel
				|| (has_baron && !c.is_stone() && c.rank == Rank::King)
				|| (has_stm && !c.is_stone() && c.rank == Rank::Queen)
				|| (has_parking && c.is_face(pareidolia)));
		row[3] = match (want_discard, want_keep) {
			(true, false) => 1.0,
			(false, true) => -1.0,
			_ => 0.0,
		};
	}
}

/// Writes `run_history_ctx` (`32` floats) surfacing The Fool target,
/// Gros Michel extinction, Ectoplasm hand penalty, Planets used, bonus
/// hands/discards, and Obelisk most-played-hand ties.
pub(super) fn write_run_history_ctx(g: &Game, out: &mut [f32]) {
	out[..RUN_HISTORY_F].fill(0.0);

	if let Some(last) = g.history.last_tarot_planet {
		let cid = match last {
			Kind::Tarot(t) => Some(center_id(Center::Tarot(t))),
			Kind::Planet(p) => Some(center_id(Center::Planet(p))),
			_ => None,
		};
		if let Some(id) = cid {
			out[0] = 1.0;
			out[1] = f32::from(id + 1);
		}
	}
	out[2] = if g.history.gros_michel_extinct { 1.0 } else { 0.0 };
	out[3] = num::feat(g.run.ecto_minus);
	out[4] = num::feat((f64::from(g.history.planets_used.count()) / 12.0).clamp(0.0, 1.0));
	out[5] = num::feat(g.round.bonus_next_hands);
	out[6] = num::feat(g.round.bonus_discards);
	let has_obelisk = g
		.areas
		.jokers
		.iter()
		.any(|j| !j.core.debuff && !j.core.face_down && j.kind == Kind::Joker(Joker::Obelisk));
	out[7] = if has_obelisk { 1.0 } else { 0.0 };

	let max_played = HandType::ALL
		.iter()
		.map(|&h| g.hands[h].played)
		.fold(0.0f64, f64::max);
	if max_played > 0.0 {
		for &h in &HandType::ALL {
			if g.hands[h].played >= max_played - 1e-9 {
				out[8 + (h as usize)] = 1.0;
			}
		}
	}

	for (i, &p) in ALL_PLANETS.iter().enumerate().take(12) {
		if g.history.planets_used.contains(p) {
			out[20 + i] = 1.0;
		}
	}
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::Stake;
	use crate::actions::Action;
	use crate::card::{Card, PlayingCard};
	use crate::data::{Back, Planet, Tarot};
	use crate::game::Game;

	#[test]
	fn discard_preview_and_run_history_encode_outs_and_fool() {
		let mut g = Game::new_run("DISC001", Back::Red, Stake::Gold);
		g.step(Action::SelectBlind).expect("enter combat");
		assert_eq!(g.flow.state, State::SelectingHand);

		// Give Mail-In Rebate targeting Two, Baron, Obelisk, and tracked run history.
		g.areas.jokers.push(Card::new(1, Kind::Joker(Joker::Mail)));
		g.areas.jokers.push(Card::new(2, Kind::Joker(Joker::Obelisk)));
		g.round.mail_rank.rank = Rank::Two;
		g.history.last_tarot_planet = Some(Kind::Tarot(Tarot::Hermit));
		g.history.gros_michel_extinct = true;
		g.run.ecto_minus = 2.0;
		g.history.planets_used.insert(Planet::Jupiter);
		g.hands[HandType::Pair].played = 4.0;
		g.hands[HandType::Flush].played = 4.0;

		// Build 4 Hearts + 1 Purple Seal Two of Clubs in hand.
		g.areas.hand.cards.clear();
		for (i, r) in [Rank::Ace, Rank::King, Rank::Queen, Rank::Jack].into_iter().enumerate() {
			g.areas.hand.cards.push(PlayingCard::new(i as u32, Suit::Hearts, r));
		}
		let mut c4 = PlayingCard::new(4, Suit::Clubs, Rank::Two);
		c4.seal = Some(Seal::Purple);
		g.areas.hand.cards.push(c4);
		g.areas.hand.cards[0].seal = Some(Seal::Blue);

		let mut ctx = [0.0f32; DISCARD_CTX_F];
		let mut cards = [0.0f32; MAX_HAND * DISCARD_CARD_F];
		write_discard_preview(&g, true, &mut ctx, &mut cards);

		assert_eq!(ctx[0], 1.0);
		assert!(ctx[2] > 0.5, "4-flush with ~9 outs should have high p_complete_flush_1: {}", ctx[2]);
		assert_eq!(cards[0], 1.0, "Heart card is flush keeper");
		assert_eq!(cards[3], -1.0, "Blue Seal Ace is keep target (-1)");
		assert_eq!(cards[4 * 4 + 0], 0.0, "Club card is not flush keeper");
		assert_eq!(cards[4 * 4 + 3], 1.0, "Purple Seal / Rebate Two is discard target (+1)");

		let mut hist = [0.0f32; RUN_HISTORY_F];
		write_run_history_ctx(&g, &mut hist);
		assert_eq!(hist[0], 1.0);
		assert!(hist[1] > 0.0, "Fool center_id must be positive");
		assert_eq!(hist[2], 1.0);
		assert!(hist[3] > 0.0);
		assert_eq!(hist[7], 1.0, "Obelisk active flag");
		assert_eq!(hist[8 + HandType::Pair as usize], 1.0, "Obelisk tie Pair");
		assert_eq!(hist[8 + HandType::Flush as usize], 1.0, "Obelisk tie Flush");
		let jup_idx = ALL_PLANETS.iter().position(|&p| p == Planet::Jupiter).unwrap();
		assert_eq!(hist[20 + jup_idx], 1.0);

		// Hypergeometric boundary sanity check.
		assert!((p_at_least_one(10, 0, 5) - 0.0).abs() < 1e-12);
		assert!((p_at_least_one(10, 6, 5) - 1.0).abs() < 1e-12);
	}

	#[test]
	fn discard_preview_prefers_high_chip_flush_target_on_tie() {
		let mut g = Game::new_run("DISCCHIP", Back::Black, Stake::Gold);
		g.step(Action::SelectBlind).expect("enter combat");
		assert_eq!(g.flow.state, State::SelectingHand);

		// Give equal remaining outs (9 Diamonds, 9 Clubs) in deck.
		g.areas.deck.clear();
		for i in 0..9u32 {
			g.areas.deck.push(PlayingCard::new(100 + i, Suit::Diamonds, Rank::Three));
			g.areas.deck.push(PlayingCard::new(200 + i, Suit::Clubs, Rank::Three));
		}

		// Hand: 4 high Diamonds (AD TD 7D 4D) vs 4 low Clubs (2C 3C 4C 5C).
		g.areas.hand.cards.clear();
		for (i, r) in [Rank::Ace, Rank::Ten, Rank::Seven, Rank::Four].into_iter().enumerate() {
			g.areas.hand.cards.push(PlayingCard::new(i as u32, Suit::Diamonds, r));
		}
		for (i, r) in [Rank::Two, Rank::Three, Rank::Four, Rank::Five].into_iter().enumerate() {
			g.areas.hand.cards.push(PlayingCard::new(4 + i as u32, Suit::Clubs, r));
		}

		let mut ctx = [0.0f32; DISCARD_CTX_F];
		let mut cards = [0.0f32; MAX_HAND * DISCARD_CARD_F];
		write_discard_preview(&g, true, &mut ctx, &mut cards);

		// Diamonds (high chips) must be marked as flush keepers (cards[slot*4 + 0] == 1.0), not Clubs.
		assert_eq!(cards[0], 1.0, "AD should be flush keeper");
		assert_eq!(cards[4], 1.0, "TD should be flush keeper");
		assert_eq!(cards[16], 0.0, "2C should not be flush keeper");
		assert_eq!(cards[28], 0.0, "5C should not be flush keeper");
	}

	#[test]
	fn discard_preview_marks_hit_road_castle_and_faceless() {
		let mut g = Game::new_run("DISCOUTL", Back::Red, Stake::Gold);
		g.step(Action::SelectBlind).expect("enter combat");
		g.areas.jokers.clear();
		g.inject(crate::inject::Inject::joker(Joker::HitTheRoad));
		g.inject(crate::inject::Inject::joker(Joker::Castle));
		g.inject(crate::inject::Inject::joker(Joker::Faceless));
		g.round.castle_suit = Suit::Hearts;
		g.areas.hand.cards.clear();
		let cards_spec = [
			(Suit::Clubs, Rank::Jack),   // 0: HitTheRoad + Faceless
			(Suit::Hearts, Rank::Four),  // 1: Castle
			(Suit::Spades, Rank::King),  // 2: Faceless
			(Suit::Diamonds, Rank::Queen), // 3: Faceless
			(Suit::Spades, Rank::Three), // 4: plain non-target
		];
		for (i, (s, r)) in cards_spec.into_iter().enumerate() {
			g.areas.hand.cards.push(PlayingCard::new(i as u32, s, r));
		}
		// Give slot 2 a Blue Seal so want_keep balances want_discard -> 0.0 (never suggest discarding Blue Seal!).
		g.areas.hand.cards[2].seal = Some(Seal::Blue);

		let mut ctx = [0.0f32; DISCARD_CTX_F];
		let mut out = [0.0f32; MAX_HAND * DISCARD_CARD_F];
		write_discard_preview(&g, true, &mut ctx, &mut out);
		assert_eq!(out[0 * 4 + 3], 1.0, "Jack must be marked want_discard");
		assert_eq!(out[1 * 4 + 3], 1.0, "Castle suit Heart must be marked want_discard");
		assert_eq!(out[2 * 4 + 3], 0.0, "Blue Seal King must cancel to 0.0");
		assert_eq!(out[3 * 4 + 3], 1.0, "3rd face (Queen) must be marked want_discard for Faceless");
		assert_eq!(out[4 * 4 + 3], 0.0, "Plain 3 must remain 0.0");
	}
}
