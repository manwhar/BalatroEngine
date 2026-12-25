//! Masked joker-trigger filters (`TRIGGER_JOKER_i`, reusing unused `ACT_JOKER_FRONT + i` IDs).
//!
//! When `--joker-filters` is enabled, selecting a triggerable joker in `State::SelectingHand`
//! applies a zero-cost, zero-turn AND-composed filter narrowing `(mode, lo, hi, elig, ht_mask)`
//! for the next `PLAY*` or `DISCARD` action. The active filter clears automatically on any
//! non-filter action, and never exposes hidden/face-down card identities.

use super::hand_eval::{MAX_HAND, core_ctx_filtered, core_rule};
use super::obs::MAX_JOKERS;
use crate::card::{Kind, PlayingCard};
use crate::data::{BlindKind, HandType, Joker, Rank, Suit};
use crate::game::{Game, State};
use crate::num;

/// Bitmask allowing all 11 declared hands (`0..11`) plus plain `ACT_PLAY` (bit `12`).
pub(crate) const ALL_PLAY_HT: u16 = (1u16 << 13) - 1;
/// Maximum number of joker filters that may be composed before a Play/Discard.
pub(crate) const MAX_FILTER_STEPS: u8 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FilterMode {
	Play,
	Discard,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct JokerFilter {
	pub(crate) mode: FilterMode,
	pub(crate) lo: i32,
	pub(crate) hi: i32,
	pub(crate) elig: u32,
	pub(crate) ht_mask: u16,
}

#[inline]
fn card_hidden(pc: &PlayingCard, hide_face_down: bool) -> bool {
	hide_face_down && pc.core.face_down
}

#[inline]
fn hand_bits_for<F>(g: &Game, hide_face_down: bool, mut pred: F) -> u32
where
	F: FnMut(&PlayingCard) -> bool,
{
	let mut mask = 0u32;
	for (i, pc) in g.areas.hand.cards.iter().take(MAX_HAND).enumerate() {
		if !card_hidden(pc, hide_face_down) && pred(pc) {
			mask |= 1u32 << i;
		}
	}
	mask
}

#[inline]
fn is_black_for_blackboard(pc: &PlayingCard, smeared: bool) -> bool {
	// Blackboard requires every held card to be Spades or Clubs (or Wild; Stone is neither).
	if pc.is_stone() || pc.core.debuff {
		return false;
	}
	if smeared {
		true
	} else {
		pc.suit == Suit::Spades
			|| pc.suit == Suit::Clubs
			|| pc.enhancement == crate::data::Enhancement::Wild
	}
}

#[inline]
fn matches_suit(pc: &PlayingCard, suit: Suit, smeared: bool) -> bool {
	if pc.is_stone() || pc.core.debuff {
		return false;
	}
	if pc.enhancement == crate::data::Enhancement::Wild {
		return true;
	}
	if smeared {
		matches!(
			(pc.suit, suit),
			(Suit::Hearts | Suit::Diamonds, Suit::Hearts | Suit::Diamonds)
				| (Suit::Spades | Suit::Clubs, Suit::Spades | Suit::Clubs)
		)
	} else {
		pc.suit == suit
	}
}

#[inline]
fn card_rank_id(pc: &PlayingCard) -> Option<u8> {
	if pc.is_stone() || pc.core.debuff {
		return None;
	}
	let id = pc.rank.id();
	(2..=14).contains(&id).then_some(id)
}

#[inline]
fn is_scoring_face(pc: &PlayingCard, pareidolia: bool) -> bool {
	!pc.is_stone() && !pc.core.debuff && pc.is_face(pareidolia)
}

/// Computes the filter implied by joker `joker_idx` on the current `SelectingHand` state,
/// or `None` if that joker is inactive/debuffed/hidden or imposes no deterministic narrowing.
#[must_use]
pub(crate) fn joker_filter_for(
	g: &Game, joker_idx: usize, hide_face_down: bool,
) -> Option<JokerFilter> {
	if g.flow.state != State::SelectingHand || g.is_terminal() {
		return None;
	}
	let j = g.areas.jokers.get(joker_idx)?;
	if joker_idx >= MAX_JOKERS || j.core.debuff || (hide_face_down && j.core.face_down) {
		return None;
	}
	let Kind::Joker(jk) = j.kind else {
		return None;
	};
	let nh = g.areas.hand.cards.len().min(MAX_HAND);
	if nh == 0 {
		return None;
	}
	let all_hand = if nh >= 32 {
		u32::MAX
	} else {
		(1u32 << nh) - 1
	};
	let pareidolia = g.areas.pareidolia();
	let smeared = g.areas.smeared();
	let has_discards = g.round.discards_left > 0.5;

	let play_filter = |lo: i32, hi: i32, elig: u32, ht_mask: u16| -> Option<JokerFilter> {
		if elig == 0 || lo > hi || ht_mask == 0 {
			return None;
		}
		if lo <= 1 && hi >= 5 && elig == all_hand && ht_mask == ALL_PLAY_HT {
			return None;
		}
		Some(JokerFilter {
			mode: FilterMode::Play,
			lo: lo.max(1),
			hi: hi.min(5),
			elig,
			ht_mask,
		})
	};
	let disc_filter = |lo: i32, hi: i32, elig: u32| -> Option<JokerFilter> {
		if !has_discards || elig == 0 || lo > hi {
			return None;
		}
		if lo <= 1 && hi >= 5 && elig == all_hand {
			return None;
		}
		Some(JokerFilter {
			mode: FilterMode::Discard,
			lo: lo.max(1),
			hi: hi.min(5),
			elig,
			ht_mask: 0,
		})
	};

	match jk {
		// Play cardinality / single-card triggers
		Joker::Dna if g.round.hands_played < 0.5 => play_filter(1, 1, all_hand, 1u16 << 12),
		Joker::SixthSense if g.round.hands_played < 0.5 => {
			let sixes = hand_bits_for(g, hide_face_down, |pc| card_rank_id(pc) == Some(6));
			play_filter(1, 1, sixes, 1u16 << 12)
		}
		Joker::Square => play_filter(4, 4, all_hand, ALL_PLAY_HT),
		Joker::Half => play_filter(1, 3, all_hand, ALL_PLAY_HT),

		// Discard triggers
		Joker::Trading if g.round.discards_used < 0.5 => disc_filter(1, 1, all_hand),
		Joker::Mail => {
			let want = g.round.mail_rank.id.unwrap_or(g.round.mail_rank.rank).id();
			let m = hand_bits_for(g, hide_face_down, |pc| !pc.is_stone() && pc.rank.id() == want);
			disc_filter(1, 5, m)
		}
		Joker::HitTheRoad => {
			let m = hand_bits_for(g, hide_face_down, |pc| card_rank_id(pc) == Some(11));
			disc_filter(1, 5, m)
		}
		Joker::Castle => {
			let suit = g.round.castle_suit;
			let m = hand_bits_for(g, hide_face_down, |pc| matches_suit(pc, suit, smeared));
			disc_filter(1, 5, m)
		}
		Joker::Faceless => {
			let m = hand_bits_for(g, hide_face_down, |pc| {
				!pc.is_stone() && pc.is_face_from_boss(pareidolia)
			});
			if m.count_ones() >= 3 {
				disc_filter(3, 5, m)
			} else {
				None
			}
		}

		// Play card-property / anti-reset / held-value preservation
		Joker::RideTheBus => {
			let safe = hand_bits_for(g, hide_face_down, |pc| !is_scoring_face(pc, pareidolia));
			play_filter(1, 5, safe, ALL_PLAY_HT)
		}
		Joker::Blackboard => {
			// Select non-black cards to play out of hand so all remaining held cards are black.
			let mut non_black = 0u32;
			let mut any_hidden = false;
			for (i, pc) in g.areas.hand.cards.iter().take(nh).enumerate() {
				if card_hidden(pc, hide_face_down) {
					any_hidden = true;
				} else if !is_black_for_blackboard(pc, smeared) {
					non_black |= 1u32 << i;
				}
			}
			let n_nb = non_black.count_ones().cast_signed();
			if !any_hidden && n_nb >= 1 && n_nb <= 5 {
				play_filter(n_nb, n_nb, non_black, ALL_PLAY_HT)
			} else {
				None
			}
		}
		Joker::Baron => {
			// Keep non-debuffed non-stone Kings in hand by excluding them from played cards.
			let keep_out = hand_bits_for(g, hide_face_down, |pc| card_rank_id(pc) == Some(13));
			play_filter(1, 5, all_hand & !keep_out, ALL_PLAY_HT)
		}
		Joker::ShootTheMoon => {
			let keep_out = hand_bits_for(g, hide_face_down, |pc| card_rank_id(pc) == Some(12));
			play_filter(1, 5, all_hand & !keep_out, ALL_PLAY_HT)
		}
		Joker::ReservedParking => {
			let keep_out = hand_bits_for(g, hide_face_down, |pc| is_scoring_face(pc, pareidolia));
			play_filter(1, 5, all_hand & !keep_out, ALL_PLAY_HT)
		}
		Joker::Wee => {
			let m = hand_bits_for(g, hide_face_down, |pc| card_rank_id(pc) == Some(2));
			play_filter(1, 5, m, ALL_PLAY_HT)
		}
		Joker::EvenSteven => {
			let m = hand_bits_for(g, hide_face_down, |pc| {
				matches!(card_rank_id(pc), Some(2 | 4 | 6 | 8 | 10))
			});
			play_filter(1, 5, m, ALL_PLAY_HT)
		}
		Joker::OddTodd => {
			let m = hand_bits_for(g, hide_face_down, |pc| {
				matches!(card_rank_id(pc), Some(3 | 5 | 7 | 9 | 14))
			});
			play_filter(1, 5, m, ALL_PLAY_HT)
		}
		Joker::Fibonacci => {
			let m = hand_bits_for(g, hide_face_down, |pc| {
				matches!(card_rank_id(pc), Some(2 | 3 | 5 | 8 | 14))
			});
			play_filter(1, 5, m, ALL_PLAY_HT)
		}
		Joker::Hack => {
			let m = hand_bits_for(g, hide_face_down, |pc| {
				matches!(card_rank_id(pc), Some(2 | 3 | 4 | 5))
			});
			play_filter(1, 5, m, ALL_PLAY_HT)
		}
		Joker::WalkieTalkie => {
			let m = hand_bits_for(g, hide_face_down, |pc| {
				matches!(card_rank_id(pc), Some(4 | 10))
			});
			play_filter(1, 5, m, ALL_PLAY_HT)
		}
		Joker::Scholar => {
			let m = hand_bits_for(g, hide_face_down, |pc| card_rank_id(pc) == Some(14));
			play_filter(1, 5, m, ALL_PLAY_HT)
		}
		Joker::ScaryFace
		| Joker::Smiley
		| Joker::SockAndBuskin
		| Joker::Photograph
		| Joker::MidasMask => {
			let m = hand_bits_for(g, hide_face_down, |pc| is_scoring_face(pc, pareidolia));
			play_filter(1, 5, m, ALL_PLAY_HT)
		}
		Joker::Triboulet => {
			let m = hand_bits_for(g, hide_face_down, |pc| {
				matches!(card_rank_id(pc), Some(12 | 13))
			});
			play_filter(1, 5, m, ALL_PLAY_HT)
		}
		Joker::Bloodstone => {
			let m = hand_bits_for(g, hide_face_down, |pc| {
				matches_suit(pc, Suit::Hearts, smeared)
			});
			play_filter(1, 5, m, ALL_PLAY_HT)
		}
		Joker::Arrowhead => {
			let m = hand_bits_for(g, hide_face_down, |pc| {
				matches_suit(pc, Suit::Spades, smeared)
			});
			play_filter(1, 5, m, ALL_PLAY_HT)
		}
		Joker::OnyxAgate => {
			let m = hand_bits_for(g, hide_face_down, |pc| {
				matches_suit(pc, Suit::Clubs, smeared)
			});
			play_filter(1, 5, m, ALL_PLAY_HT)
		}
		Joker::RoughGem => {
			let m = hand_bits_for(g, hide_face_down, |pc| {
				matches_suit(pc, Suit::Diamonds, smeared)
			});
			play_filter(1, 5, m, ALL_PLAY_HT)
		}
		Joker::Ancient => {
			let suit = g.round.ancient_suit;
			let m = hand_bits_for(g, hide_face_down, |pc| matches_suit(pc, suit, smeared));
			play_filter(1, 5, m, ALL_PLAY_HT)
		}
		Joker::Idol => {
			let want = g.round.idol_card.id.unwrap_or(g.round.idol_card.rank).id();
			let suit = g.round.idol_card.suit;
			let m = hand_bits_for(g, hide_face_down, |pc| {
				card_rank_id(pc) == Some(want) && matches_suit(pc, suit, smeared)
			});
			play_filter(1, 5, m, ALL_PLAY_HT)
		}

		// Play hand-type triggers
		Joker::CardSharp => {
			let mut ht_mask = 0u16;
			for (h, ht) in HandType::ALL.into_iter().enumerate().take(11) {
				if g.hands[ht].played_this_round > 0.5 {
					ht_mask |= 1u16 << h;
				}
			}
			if ht_mask == 0 && g.hands[HandType::HighCard].played_this_round > 0.5 {
				ht_mask = 1u16 << 12;
			}
			play_filter(1, 5, all_hand, ht_mask)
		}
		Joker::Obelisk => {
			let max_p = HandType::ALL
				.into_iter()
				.map(|ht| g.hands[ht].played)
				.fold(0.0f64, f64::max);
			if max_p < 0.5 {
				return None;
			}
			let mut ht_mask = 0u16;
			for (h, ht) in HandType::ALL.into_iter().enumerate().take(11) {
				if g.hands[ht].played < max_p - 0.5 {
					ht_mask |= 1u16 << h;
				}
			}
			if ht_mask == 0 && g.hands[HandType::HighCard].played < max_p - 0.5 {
				ht_mask = 1u16 << 12;
			}
			play_filter(1, 5, all_hand, ht_mask)
		}
		Joker::Trousers => {
			let ht_mask = (1u16 << (HandType::TwoPair as usize))
				| (1u16 << (HandType::FullHouse as usize));
			play_filter(1, 5, all_hand, ht_mask)
		}

		_ => None,
	}
}

/// Combines two active filters with AND semantics, returning `None` if contradictory.
#[must_use]
pub(crate) fn intersect_filters(a: JokerFilter, b: JokerFilter) -> Option<JokerFilter> {
	if a.mode != b.mode {
		return None;
	}
	let lo = a.lo.max(b.lo);
	let hi = a.hi.min(b.hi);
	let elig = a.elig & b.elig;
	let ht_mask = if a.mode == FilterMode::Play {
		a.ht_mask & b.ht_mask
	} else {
		0
	};
	if lo > hi || elig == 0 || (a.mode == FilterMode::Play && ht_mask == 0) {
		return None;
	}
	Some(JokerFilter {
		mode: a.mode,
		lo,
		hi,
		elig,
		ht_mask,
	})
}

/// Combines all filters currently set in `active_bits`.
#[must_use]
pub(crate) fn combined_active_filter(
	g: &Game, active_bits: u32, hide_face_down: bool,
) -> Option<JokerFilter> {
	if active_bits == 0 || g.flow.state != State::SelectingHand || g.is_terminal() {
		return None;
	}
	let mut acc: Option<JokerFilter> = None;
	let mut bits = active_bits;
	while bits != 0 {
		let j = num::index(bits.trailing_zeros());
		bits &= bits - 1;
		let jf = joker_filter_for(g, j, hide_face_down)?;
		acc = match acc {
			None => Some(jf),
			Some(cur) => Some(intersect_filters(cur, jf)?),
		};
	}
	acc
}

/// Checks whether at least one legal Play or Discard satisfies `f` (respecting forced cards and boss limits).
#[must_use]
pub(crate) fn filter_feasible(g: &Game, f: JokerFilter, hide_face_down: bool) -> bool {
	if g.flow.state != State::SelectingHand || g.is_terminal() {
		return false;
	}
	let nh = g.areas.hand.cards.len().min(MAX_HAND);
	let mut fbits = 0u32;
	for (i, pc) in g.areas.hand.cards.iter().take(nh).enumerate() {
		if pc.forced.is_locked() {
			fbits |= 1u32 << i;
		}
	}
	if (fbits & !f.elig) != 0 {
		return false;
	}
	match f.mode {
		FilterMode::Discard => {
			if g.round.discards_left <= 0.5 {
				return false;
			}
			let elig_cnt = f.elig.count_ones().cast_signed();
			let forced_cnt = fbits.count_ones().cast_signed();
			let lo_eff = f.lo.max(1).max(forced_cnt);
			let hi_eff = f.hi.min(5).min(elig_cnt);
			hi_eff >= lo_eff
		}
		FilterMode::Play => {
			let boss_lo = if g.blind.active(BlindKind::Psychic) {
				5
			} else {
				1
			};
			let elig_cnt = f.elig.count_ones().cast_signed();
			let forced_cnt = fbits.count_ones().cast_signed();
			let lo_eff = f.lo.max(boss_lo).max(1);
			let hi_eff = f.hi.min(5).min(elig_cnt);
			if hi_eff < lo_eff.max(forced_cnt) {
				return false;
			}
			let ctx = core_ctx_filtered(g, hide_face_down, f.elig, lo_eff, hi_eff);
			for h in 0..=12usize {
				if ((f.ht_mask >> h) & 1) == 0 {
					continue;
				}
				let (cm, stop) = core_rule(&ctx, h, fbits);
				if cm != 0 || stop {
					return true;
				}
			}
			false
		}
	}
}

/// Bitmask of jokers `j` that can legally be toggled ON right now to strictly narrow the next action.
#[must_use]
pub(crate) fn triggerable_mask(
	g: &Game, active_bits: u32, filter_steps: u8, hide_face_down: bool,
) -> u32 {
	if filter_steps >= MAX_FILTER_STEPS || g.flow.state != State::SelectingHand || g.is_terminal() {
		return 0;
	}
	let nj = g.areas.jokers.len().min(MAX_JOKERS);
	let nh = g.areas.hand.cards.len().min(MAX_HAND);
	if nj == 0 || nh == 0 {
		return 0;
	}
	let all_hand = if nh >= 32 {
		u32::MAX
	} else {
		(1u32 << nh) - 1
	};
	let cur = if active_bits != 0 {
		match combined_active_filter(g, active_bits, hide_face_down) {
			Some(c) => Some(c),
			None => return 0,
		}
	} else {
		None
	};
	let mut out = 0u32;
	for j in 0..nj {
		if ((active_bits >> j) & 1) != 0 {
			continue;
		}
		let Some(jf) = joker_filter_for(g, j, hide_face_down) else {
			continue;
		};
		let comb = match cur {
			None => jf,
			Some(c) => {
				let Some(next) = intersect_filters(c, jf) else {
					continue;
				};
				if next == c {
					continue;
				}
				next
			}
		};
		if comb.mode == FilterMode::Play && comb.lo <= 1 && comb.hi >= 5 && comb.elig == all_hand && comb.ht_mask == ALL_PLAY_HT {
			continue;
		}
		if filter_feasible(g, comb, hide_face_down) {
			out |= 1u32 << j;
		}
	}
	out
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::balatro::{ACT_DISCARD, ACT_JOKER_FRONT, ACT_PLAY, ACT_PLAY_HAND, BalConfig, BalEnv, N_ACTIONS};
	use crate::data::{Back, BlindKind};
	use crate::inject::Inject;
	use crate::Stake;

	fn setup_selecting_hand(jokers: &[Joker], blind: BlindKind) -> BalEnv {
		let cfg = BalConfig {
			back: Back::Red,
			stake: Stake::White,
			joker_filters: true,
			hide_face_down: true,
			..BalConfig::default()
		};
		let mut env = BalEnv::new(cfg);
		env.reset("JF123456");
		env.g.blind.kind = Some(blind);
		env.g.blind_select.boss = blind;
		let _ = env.step_select(2, &[]); // ACT_SELECT_BLIND
		env.g.areas.jokers.clear();
		for &jk in jokers {
			env.g.inject(Inject::joker(jk));
		}
		env.g.blind.kind = Some(blind);
		env.refresh_core();
		env
	}

	#[test]
	fn test_dna_sixth_trading_square_half_psychic() {
		let mut env = setup_selecting_hand(&[Joker::Dna, Joker::Trading, Joker::Square, Joker::Half], BlindKind::Small);
		let tm = triggerable_mask(&env.g, 0, 0, true);
		assert_ne!(tm & 1, 0, "DNA should be triggerable on hand 1");
		assert_ne!(tm & 2, 0, "Trading should be triggerable on discard 1");
		assert_ne!(tm & 4, 0, "Square should be triggerable");
		assert_ne!(tm & 8, 0, "Half should be triggerable on Small blind");

		// Hand 2 disables DNA; Discard 2 disables Trading
		env.g.round.hands_played = 1.0;
		env.g.round.discards_used = 1.0;
		assert!(joker_filter_for(&env.g, 0, true).is_none());
		assert!(joker_filter_for(&env.g, 1, true).is_none());

		// Psychic (must play 5) makes Half (max 3) infeasible / not triggerable
		env.g.blind.kind = Some(BlindKind::Psychic);
		assert!((triggerable_mask(&env.g, 0, 0, true) & 8) == 0);

		// SixthSense triggers only when a 6 is held on hand 1
		let mut e6 = setup_selecting_hand(&[Joker::SixthSense], BlindKind::Small);
		e6.g.areas.hand.cards.truncate(2);
		e6.g.areas.hand.cards[0].rank = Rank::Five;
		e6.g.areas.hand.cards[1].rank = Rank::Seven;
		assert!(joker_filter_for(&e6.g, 0, true).is_none());
		e6.g.areas.hand.cards[0].rank = Rank::Six;
		e6.g.areas.hand.cards[0].core.debuff = false;
		e6.g.areas.hand.cards[0].enhancement = crate::data::Enhancement::Base;
		let jf6 = joker_filter_for(&e6.g, 0, true).expect("SixthSense with a 6");
		assert_eq!((jf6.lo, jf6.hi, jf6.elig), (1, 1, 1));
	}

	#[test]
	fn test_rtb_blackboard_cardsharp_obelisk_and_compose() {
		let mut env = setup_selecting_hand(
			&[Joker::RideTheBus, Joker::Blackboard, Joker::CardSharp, Joker::Obelisk, Joker::Square],
			BlindKind::Small,
		);
		// Build controlled 5-card hand: 0=King(Hearts), 1=2(Clubs), 2=3(Spades), 3=4(Clubs), 4=5(Spades)
		env.g.areas.hand.cards.truncate(5);
		for (i, (r, s)) in [
			(Rank::King, Suit::Hearts),
			(Rank::Two, Suit::Clubs),
			(Rank::Three, Suit::Spades),
			(Rank::Four, Suit::Clubs),
			(Rank::Five, Suit::Spades),
		]
		.into_iter()
		.enumerate()
		{
			let c = &mut env.g.areas.hand.cards[i];
			c.rank = r;
			c.suit = s;
			c.enhancement = crate::data::Enhancement::Base;
			c.core.debuff = false;
			c.core.face_down = false;
		}
		// RideTheBus excludes index 0 (King)
		let rtb = joker_filter_for(&env.g, 0, true).unwrap();
		assert_eq!(rtb.elig, 0b11110);
		// Blackboard selects only index 0 (non-black King of Hearts) to clear hand
		let bb = joker_filter_for(&env.g, 1, true).unwrap();
		assert_eq!((bb.lo, bb.hi, bb.elig), (1, 1, 0b00001));

		// CardSharp: mark Pair played this round
		env.g.hands[HandType::Pair].played_this_round = 1.0;
		let cs = joker_filter_for(&env.g, 2, true).unwrap();
		assert_eq!(cs.ht_mask, 1u16 << (HandType::Pair as usize));

		// Obelisk: Flush most played -> excludes Flush
		env.g.hands[HandType::Flush].played = 5.0;
		let ob = joker_filter_for(&env.g, 3, true).unwrap();
		assert_eq!((ob.ht_mask >> (HandType::Flush as usize)) & 1, 0);
		assert_eq!((ob.ht_mask >> (HandType::Pair as usize)) & 1, 1);

		// Compose RideTheBus (elig=0b11110) + Square (lo=4, hi=4) -> exactly cards {1,2,3,4}
		env.refresh_core();
		let info1 = env.step_select(num::id(ACT_JOKER_FRONT + 0), &[]);
		assert_eq!(info1.illegal, 0);
		assert_eq!(env.active_joker_filters, 1);
		let info2 = env.step_select(num::id(ACT_JOKER_FRONT + 4), &[]);
		assert_eq!(info2.illegal, 0);
		assert_eq!(env.active_joker_filters, (1 << 0) | (1 << 4));

		let mut m = [0u8; N_ACTIONS];
		env.mask(&mut m);
		assert_eq!(m[ACT_DISCARD], 0, "Play filter must mask Discard");
		assert_eq!(m[ACT_PLAY], 1);
		// Play the 4 non-face cards {1,2,3,4} -> clears active_joker_filters
		let info_p = env.step_select(num::id(ACT_PLAY), &[1, 2, 3, 4]);
		assert_eq!(info_p.illegal, 0);
		assert_eq!(env.active_joker_filters, 0);
		let _ = ACT_PLAY_HAND;
	}
}
