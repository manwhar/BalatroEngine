//! Masked joker-trigger filters (`TRIGGER_JOKER_i`, reusing unused `ACT_JOKER_FRONT + i` IDs).
//!
//! When `--joker-filters` is enabled, selecting a triggerable joker in `State::SelectingHand`
//! applies a zero-cost, zero-turn AND-composed filter narrowing `(mode, lo, hi, elig, ht_mask)`
//! for the next `PLAY*` or `DISCARD` action. The active filter clears automatically on any
//! non-filter action, and never exposes hidden/face-down card identities.

use super::hand_eval::{MAX_HAND, core_ctx_filtered, core_rule};
use super::obs::MAX_JOKERS;
use crate::card::{Kind, PlayingCard, SuitTest};
use crate::data::{BlindKind, HandType, Joker};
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
fn card_rank_id(pc: &PlayingCard) -> Option<u8> {
	if pc.is_stone() || pc.core.debuff {
		return None;
	}
	let id = pc.rank.id();
	(2..=14).contains(&id).then_some(id)
}

#[inline]
fn is_scoring_face(pc: &PlayingCard, pareidolia: bool) -> bool {
	pc.is_face(pareidolia)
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
		// Play cardinality / solo triggers (exact with (lo, hi, elig, ht_mask))
		Joker::Dna if g.round.hands_played < 0.5 => play_filter(1, 1, all_hand, 1u16 << 12),
		Joker::SixthSense if g.round.hands_played < 0.5 => {
			let has_room = num::float(g.areas.consumables.len()) < g.areas.limits.consumables.limit;
			if !has_room {
				return None;
			}
			let sixes = hand_bits_for(g, hide_face_down, |pc| card_rank_id(pc) == Some(6));
			play_filter(1, 1, sixes, 1u16 << 12)
		}
		Joker::Square => play_filter(4, 4, all_hand, ALL_PLAY_HT),
		Joker::Half => play_filter(1, 3, all_hand, ALL_PLAY_HT),

		// Discard cardinality trigger (exact)
		Joker::Trading if g.round.discards_used < 0.5 => disc_filter(1, 1, all_hand),

		// Play exclusion / anti-reset / held-value preservation (exact)
		Joker::RideTheBus => {
			let safe = hand_bits_for(g, hide_face_down, |pc| !is_scoring_face(pc, pareidolia));
			play_filter(1, 5, safe, ALL_PLAY_HT)
		}
		Joker::Blackboard => {
			// Select non-black cards to play out of hand so all remaining held cards are black.
			// Uses exact `pc.is_black(smeared)` matching `sim/src/joker/scoring.rs` (debuffed Spades/Clubs count as black).
			let mut non_black = 0u32;
			let mut any_hidden = false;
			for (i, pc) in g.areas.hand.cards.iter().take(nh).enumerate() {
				if card_hidden(pc, hide_face_down) {
					any_hidden = true;
				} else if !pc.is_black(smeared) {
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

		// Play hand-type triggers (exact; when HighCard is the only allowed hand, restrict to 1..1 so
		// ACT_PLAY cannot accidentally make a forbidden Pair/Flush)
		Joker::CardSharp => {
			let mut ht_mask = 0u16;
			for (h, ht) in HandType::ALL.into_iter().enumerate().take(11) {
				if g.hands[ht].played_this_round > 0.5 {
					ht_mask |= 1u16 << h;
				}
			}
			if ht_mask != 0 {
				play_filter(1, 5, all_hand, ht_mask)
			} else if g.hands[HandType::HighCard].played_this_round > 0.5 {
				play_filter(1, 1, all_hand, 1u16 << 12)
			} else {
				None
			}
		}
		Joker::Obelisk => {
			// Exact match to `joker/scoring.rs::played_most`: only a STRICT unique max visible hand resets Obelisk.
			let mut unique_max: Option<HandType> = None;
			for ht in HandType::ALL {
				let hl = &g.hands[ht];
				if hl.visible && hl.played > 0.5 {
					let strict_max = HandType::ALL.into_iter().all(|o| {
						o == ht || !g.hands[o].visible || g.hands[o].played < hl.played
					});
					if strict_max {
						unique_max = Some(ht);
						break;
					}
				}
			}
			let bad_ht = unique_max?;
			let mut ht_mask = 0u16;
			for (h, ht) in HandType::ALL.into_iter().enumerate().take(11) {
				if ht != bad_ht {
					ht_mask |= 1u16 << h;
				}
			}
			let non_hc = JokerFilter {
				mode: FilterMode::Play,
				lo: 1,
				hi: 5,
				elig: all_hand,
				ht_mask,
			};
			if filter_feasible(g, non_hc, hide_face_down) {
				Some(non_hc)
			} else if bad_ht != HandType::HighCard {
				play_filter(1, 1, all_hand, 1u16 << 12)
			} else {
				None
			}
		}
		Joker::Trousers => {
			let ht_mask = (1u16 << (HandType::TwoPair as usize))
				| (1u16 << (HandType::FullHouse as usize))
				| (1u16 << (HandType::FlushHouse as usize));
			play_filter(1, 5, all_hand, ht_mask)
		}
		Joker::TodoList => match j.ab.to_do {
			Some(HandType::HighCard) => play_filter(1, 1, all_hand, 1u16 << 12),
			Some(ht) => play_filter(1, 5, all_hand, 1u16 << (ht as usize)),
			None => None,
		},
		Joker::Runner => {
			let ht_mask = (1u16 << (HandType::Straight as usize))
				| (1u16 << (HandType::StraightFlush as usize));
			play_filter(1, 5, all_hand, ht_mask)
		}
		Joker::Superposition => {
			let has_room = num::float(g.areas.consumables.len()) < g.areas.limits.consumables.limit;
			let has_ace = hand_bits_for(g, hide_face_down, |pc| card_rank_id(pc) == Some(14)) != 0;
			if !has_room || !has_ace {
				return None;
			}
			let ht_mask = (1u16 << (HandType::Straight as usize))
				| (1u16 << (HandType::StraightFlush as usize));
			play_filter(1, 5, all_hand, ht_mask)
		}

		// Discard economy / scaling triggers (exact)
		Joker::Faceless => {
			let faces = hand_bits_for(g, hide_face_down, |pc| is_scoring_face(pc, pareidolia));
			if faces.count_ones() >= 3 {
				disc_filter(3, 5, faces)
			} else {
				None
			}
		}
		Joker::HitTheRoad => {
			let jacks = hand_bits_for(g, hide_face_down, |pc| card_rank_id(pc) == Some(11));
			disc_filter(1, 5, jacks)
		}
		Joker::Castle => {
			let cs = g.round.castle_suit;
			let ccards = hand_bits_for(g, hide_face_down, |pc| {
				!pc.core.debuff && pc.is_suit(cs, SuitTest::Scoring, smeared)
			});
			disc_filter(1, 5, ccards)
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
	use crate::data::{Back, BlindKind, Rank, Suit};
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

		// Obelisk: Flush most played -> on a high-card-only hand [K,2,3,4,5], falls back to safe solo HighCard (lo=1,hi=1,bit 12)
		env.g.hands[HandType::Flush].played = 5.0;
		let ob = joker_filter_for(&env.g, 3, true).unwrap();
		assert_eq!((ob.lo, ob.hi, ob.ht_mask), (1, 1, 1u16 << 12));
		// With a Pair in hand (e.g. two Twos), Obelisk exposes safe non-HighCard hands excluding Flush
		env.g.areas.hand.cards[2].rank = Rank::Two;
		let ob_p = joker_filter_for(&env.g, 3, true).unwrap();
		assert_eq!((ob_p.ht_mask >> (HandType::Flush as usize)) & 1, 0);
		assert_eq!((ob_p.ht_mask >> (HandType::Pair as usize)) & 1, 1);
		// Tie for max (Flush=5, Pair=5) -> neither resets Obelisk, so filter returns None
		env.g.hands[HandType::Pair].played = 5.0;
		assert!(joker_filter_for(&env.g, 3, true).is_none());
		env.g.hands[HandType::Pair].played = 0.0;
		env.g.areas.hand.cards[2].rank = Rank::Three;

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

	#[test]
	fn test_v2_pruning_smeared_blackboard_highcard_and_trousers() {
		// 1. Pruned kicker-banning scoring jokers must return None.
		let env_pruned = setup_selecting_hand(
			&[Joker::Photograph, Joker::Mail, Joker::Wee, Joker::EvenSteven],
			BlindKind::Small,
		);
		for j in 0..4 {
			assert!(joker_filter_for(&env_pruned.g, j, true).is_none(), "pruned joker idx={j} should not expose filter");
		}

		// 2. Blackboard + Smeared must NOT treat Hearts/Diamonds as black!
		let mut env_bb = setup_selecting_hand(&[Joker::Blackboard, Joker::Smeared], BlindKind::Small);
		env_bb.g.areas.hand.cards.truncate(3);
		for (i, s) in [Suit::Hearts, Suit::Spades, Suit::Clubs].into_iter().enumerate() {
			let c = &mut env_bb.g.areas.hand.cards[i];
			c.rank = Rank::Five;
			c.suit = s;
			c.enhancement = crate::data::Enhancement::Base;
			c.core.debuff = false;
			c.core.face_down = false;
		}
		let bb = joker_filter_for(&env_bb.g, 0, true).expect("Heart is non-black even with Smeared");
		assert_eq!((bb.lo, bb.hi, bb.elig), (1, 1, 0b001));

		// 3. CardSharp HighCard-only must restrict lo=1, hi=1 so ACT_PLAY cannot form forbidden hands.
		let mut env_cs = setup_selecting_hand(&[Joker::CardSharp, Joker::Trousers], BlindKind::Small);
		env_cs.g.hands[HandType::HighCard].played_this_round = 1.0;
		let cs = joker_filter_for(&env_cs.g, 0, true).expect("CardSharp HighCard-only");
		assert_eq!((cs.lo, cs.hi, cs.ht_mask), (1, 1, 1u16 << 12));

		// 4. Trousers must include TwoPair, FullHouse, and FlushHouse.
		let tr = joker_filter_for(&env_cs.g, 1, true).expect("Trousers filter");
		assert_ne!(tr.ht_mask & (1u16 << (HandType::FlushHouse as usize)), 0);

		// 5. Pareidolia + Stone: Stone card IS a face card, so RideTheBus must exclude it!
		let mut env_par = setup_selecting_hand(&[Joker::RideTheBus, Joker::Pareidolia], BlindKind::Small);
		env_par.g.areas.hand.cards.truncate(2);
		env_par.g.areas.hand.cards[0].enhancement = crate::data::Enhancement::Stone;
		env_par.g.areas.hand.cards[0].core.debuff = false;
		env_par.g.areas.hand.cards[0].core.face_down = false;
		env_par.g.areas.hand.cards[1].rank = Rank::Five;
		env_par.g.areas.hand.cards[1].enhancement = crate::data::Enhancement::Base;
		env_par.g.areas.hand.cards[1].core.debuff = true; // debuffed card is NOT a face card
		env_par.g.areas.hand.cards[1].core.face_down = false;
		let rtb_par = joker_filter_for(&env_par.g, 0, true).expect("debuffed card safe, stone excluded");
		assert_eq!(rtb_par.elig, 0b10, "Under Pareidolia, non-debuffed Stone card must be excluded by RideTheBus");
	}

	#[test]
	fn test_v3_outlier_filters() {
		let mut env = setup_selecting_hand(
			&[
				Joker::TodoList,
				Joker::Runner,
				Joker::Superposition,
				Joker::Faceless,
				Joker::HitTheRoad,
				Joker::Castle,
			],
			BlindKind::Small,
		);
		env.g.areas.consumables.clear();
		env.g.round.discards_left = 2.0;
		env.g.round.castle_suit = Suit::Hearts;
		env.g.areas.hand.cards.truncate(6);
		let specs = [
			(Suit::Hearts, Rank::Ace),
			(Suit::Hearts, Rank::King),
			(Suit::Clubs, Rank::Queen),
			(Suit::Diamonds, Rank::Jack),
			(Suit::Spades, Rank::Ten),
			(Suit::Spades, Rank::Two),
		];
		for (i, (s, r)) in specs.into_iter().enumerate() {
			let c = &mut env.g.areas.hand.cards[i];
			c.suit = s;
			c.rank = r;
			c.enhancement = crate::data::Enhancement::Base;
			c.core.debuff = false;
			c.core.face_down = false;
		}

		// TodoList HighCard -> lo=1, hi=1, bit 12
		env.g.areas.jokers[0].ab.to_do = Some(HandType::HighCard);
		let td_hc = joker_filter_for(&env.g, 0, true).expect("TodoList HighCard");
		assert_eq!((td_hc.mode, td_hc.lo, td_hc.hi, td_hc.ht_mask), (FilterMode::Play, 1, 1, 1u16 << 12));
		// TodoList Pair -> lo=1, hi=5, Pair bit
		env.g.areas.jokers[0].ab.to_do = Some(HandType::Pair);
		let td_p = joker_filter_for(&env.g, 0, true).expect("TodoList Pair");
		assert_eq!((td_p.lo, td_p.hi, td_p.ht_mask), (1, 5, 1u16 << (HandType::Pair as usize)));
		// TodoList None -> None
		env.g.areas.jokers[0].ab.to_do = None;
		assert!(joker_filter_for(&env.g, 0, true).is_none());

		// Runner -> Straight | StraightFlush
		let rn = joker_filter_for(&env.g, 1, true).expect("Runner");
		let st_mask = (1u16 << (HandType::Straight as usize)) | (1u16 << (HandType::StraightFlush as usize));
		assert_eq!((rn.mode, rn.ht_mask), (FilterMode::Play, st_mask));

		// Superposition -> requires Ace + consumable room
		let sp = joker_filter_for(&env.g, 2, true).expect("Superposition with Ace + room");
		assert_eq!((sp.mode, sp.ht_mask), (FilterMode::Play, st_mask));
		env.g.areas.hand.cards[0].rank = Rank::Nine;
		assert!(joker_filter_for(&env.g, 2, true).is_none(), "Superposition requires Ace");
		env.g.areas.hand.cards[0].rank = Rank::Ace;

		// Faceless -> 3 faces (K=1, Q=2, J=3) -> lo=3, hi=5, elig=0b001110
		let fc = joker_filter_for(&env.g, 3, true).expect("Faceless with 3 faces");
		assert_eq!((fc.mode, fc.lo, fc.hi, fc.elig), (FilterMode::Discard, 3, 5, 0b001110));
		env.g.areas.hand.cards[1].rank = Rank::Eight;
		assert!(joker_filter_for(&env.g, 3, true).is_none(), "Faceless needs >=3 faces");

		// HitTheRoad -> Jack at slot 3
		let htr = joker_filter_for(&env.g, 4, true).expect("HitTheRoad with Jack");
		assert_eq!((htr.mode, htr.lo, htr.hi, htr.elig), (FilterMode::Discard, 1, 5, 0b001000));

		// Castle -> Hearts at slots 0, 1
		let cas = joker_filter_for(&env.g, 5, true).expect("Castle with Hearts");
		assert_eq!((cas.mode, cas.lo, cas.hi, cas.elig), (FilterMode::Discard, 1, 5, 0b000011));
		// No discards left -> Discard filters return None
		env.g.round.discards_left = 0.0;
		assert!(joker_filter_for(&env.g, 4, true).is_none());
		assert!(joker_filter_for(&env.g, 5, true).is_none());
	}
}
