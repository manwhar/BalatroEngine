//! Phase E1.5 / E2 exact remaining-deck discard-for-outs & safe-farm solver.

use std::array::from_fn;
use std::cmp::Reverse;

use crate::actions::Action;
use crate::balatro::{MAX_HAND, core_ctx};
use crate::card::{CardMask, PlayingCard, SuitTest};
use crate::data::{Back, BlindKind, Edition, Enhancement, HandType, Joker, Rank, Seal, Suit};
use crate::game::{Game, Scratch};
use crate::hand_eval;
use crate::num;
use crate::obs::Scenarios;
use crate::obs::candidates::preview_in;
use crate::rng;
use crate::round::debuffs_play;

use super::CombatEconWeights;
use super::bucket::KnownDeck;
use super::fast_score::ScoreEnv;
use super::play::{PlayCand, apply_play_order_in_scratch};

const MAX_DISCARD_STAGE1: usize = 384;
const TOP_DISCARD_FINALISTS: usize = 16;
const DISCARD_CRN_SAMPLES: usize = 24;

/// Evaluated discard candidate in `State::SelectingHand`.
#[derive(Clone, Debug)]
pub struct DiscardCand {
	pub mask: CardMask,
	pub p_clear_1hand: f64,
	pub p_clear_multi: f64,
	pub expected_best_score: f64,
	pub econ_gain: f64,
	pub scale_gain: f64,
	pub lost_held_cost: f64,
	pub j_combat: f64,
}

/// Computes per-card kept retention loss if card `c` is discarded.
#[must_use]
fn discard_card_opportunity_cost(
	c: &PlayingCard, hide_face_down: bool, has_baron: bool, has_stm: bool, has_mime: bool,
	has_purple_room: bool, w: &CombatEconWeights,
) -> f64 {
	if hide_face_down && c.core.face_down {
		return 0.01;
	}
	if c.core.debuff {
		return 0.0;
	}
	let trig = 1.0 + f64::from(u8::from(c.seal == Some(Seal::Red))) + f64::from(u8::from(has_mime));
	let mut cost = 0.0f64;
	if c.seal == Some(Seal::Blue) {
		cost += w.w_blue_seal * 1.1;
	}
	if c.seal == Some(Seal::Red) {
		cost += w.w_scale_tick * 1.2;
	}
	if c.seal == Some(Seal::Gold) {
		cost += w.w_dollar * 1.5;
	}
	// Purple Seal is WANTED in a discard if room exists, so do not penalize discarding it then.
	if c.seal == Some(Seal::Purple) && !has_purple_room {
		cost += w.w_purple_seal * 0.2;
	}
	if c.enhancement == Enhancement::Gold {
		cost += w.w_dollar * 2.5 * trig;
	} else if c.enhancement == Enhancement::Steel {
		cost += w.w_blue_seal * 0.6 * trig;
	} else if matches!(c.enhancement, Enhancement::Glass | Enhancement::Lucky) {
		cost += w.w_scale_tick * 0.8;
	}
	if matches!(c.core.edition, Some(Edition::Polychrome | Edition::Holo)) {
		cost += w.w_scale_tick * 1.2;
	}
	if has_baron && c.has_rank(Rank::King) {
		cost += w.w_blue_seal * 0.7 * trig;
	}
	if has_stm && c.has_rank(Rank::Queen) {
		cost += w.w_blue_seal * 0.35 * trig;
	}
	cost
}

/// Evaluates immediate econ/scaling reward & opportunity cost of discarding `mask`.
#[expect(clippy::too_many_arguments, reason = "aggregates all active discard-joker rules cleanly")]
pub(crate) fn eval_discard_side_effects(
	g: &Game, senv: &ScoreEnv, mask: CardMask, nh: usize, hide_face_down: bool, w: &CombatEconWeights,
	has_mail: bool, has_burnt: bool, has_trading: bool, has_yorick: bool, has_castle: bool,
	has_hit_road: bool, has_green: bool, has_ramen: bool, has_banner: bool, has_delayed_grat: bool,
	has_faceless: bool, has_baron: bool, has_stm: bool, has_mime: bool, copier_mult: f64,
) -> (f64, f64, f64, bool) {
	let n_disc = mask.len();
	let mut econ_dollars = 0.0f64;
	let mut purples = 0.0f64;
	let mut scale_ticks = 0.0f64;
	let mut lost_cost = 0.0f64;
	let mut any_special = false;
	let mut faces = 0usize;

	let mut disc_cards: Vec<&PlayingCard> = Vec::with_capacity(n_disc);
	for idx in mask.indices() {
		if idx >= nh {
			continue;
		}
		let c = &g.areas.hand.cards[idx];
		disc_cards.push(c);
		let hidden = hide_face_down && c.core.face_down;
		if hidden {
			// Discarding a face-down card (The Fish/Mark/House/Wheel) reveals fresh face-up information cleanly.
			scale_ticks += 0.25;
			any_special = true;
		}
		if !hidden && !c.core.debuff {
			if c.seal == Some(Seal::Purple) && senv.cons_room {
				purples += 1.0;
				any_special = true;
			}
			if has_mail && c.effective_rank() == Some(g.round.mail_rank.rank) {
				econ_dollars += 5.0 * copier_mult;
				any_special = true;
			}
			if has_castle && c.is_suit(g.round.castle_suit, SuitTest::Scoring, senv.has_smeared) {
				scale_ticks += 0.4;
				any_special = true;
			}
			if has_hit_road && c.has_rank(Rank::Jack) {
				scale_ticks += 1.8;
				any_special = true;
			}
		}
		if !hidden && c.is_face(senv.has_pareidolia) {
			faces += 1;
		}
		lost_cost += discard_card_opportunity_cost(
			c,
			hide_face_down,
			has_baron,
			has_stm,
			has_mime,
			senv.cons_room,
			w,
		);
	}

	if has_faceless && faces >= 3 {
		econ_dollars += 5.0 * copier_mult;
		any_special = true;
	}
	if has_trading && g.round.discards_used <= 0.5 && n_disc == 1 {
		econ_dollars += 3.0;
		scale_ticks += 0.8; // Permanent deck thinning value
		any_special = true;
	}
	if has_burnt && g.round.discards_used <= 0.5 && !disc_cards.is_empty() && !disc_cards.iter().any(|c| hide_face_down && c.core.face_down) {
		let ph = hand_eval::evaluate(&disc_cards, senv.eval_flags);
		if let Some(top) = ph.top {
			let ht = top.hand;
			// Prefer leveling most-played hand or primary strong hands cleanly.
			let hand_prio = if ht == g.round.most_played_hand || g.hands[ht].played >= 2.0 {
				2.0
			} else if matches!(ht, HandType::HighCard | HandType::Pair) {
				1.3
			} else {
				1.0
			};
			scale_ticks += 2.2 * copier_mult * hand_prio;
			any_special = true;
		}
	}
	if has_yorick {
		scale_ticks += 0.22 * num::float(n_disc);
		any_special = true;
	}
	if has_green {
		scale_ticks -= 1.0;
	}
	if has_ramen {
		scale_ticks -= 0.15 * num::float(n_disc);
	}
	if has_banner {
		scale_ticks -= 0.85 * copier_mult;
	}
	if has_delayed_grat && g.round.discards_used <= 0.5 {
		econ_dollars -= 2.0 * g.round.discards_left.max(0.0);
	}

	// Cap purples by free consumable space.
	let free_cons = num::float(
		num::trunc(g.areas.limits.consumables.limit)
			.saturating_sub(g.areas.consumables.len()),
	);
	let effective_purples = purples.min(free_cons);

	let econ_val = econ_dollars * w.w_dollar + effective_purples * w.w_purple_seal;
	let scale_val = scale_ticks * w.w_scale_tick;
	(econ_val, scale_val, lost_cost, any_special)
}

/// Estimates typical achievable score per `HandType` under active Jokers & blind
/// by evaluating representative unenhanced cards of each hand type via [`ScoreEnv::eval_in_game`].
pub(crate) fn estimate_typical_ht_scores(
	g: &Game, senv: &ScoreEnv, kd: &KnownDeck, nh: usize, hide_face_down: bool,
) -> [f64; 12] {
	let mut out = [0.0f64; 12];
	let mut pool: Vec<PlayingCard> = Vec::new();
	for c in g.areas.hand.cards.iter().take(nh) {
		if !(hide_face_down && c.core.face_down) && !c.core.debuff {
			pool.push(c.clone());
		}
	}
	for c in kd.cards.iter().take(24) {
		if !c.core.debuff {
			pool.push(c.clone());
		}
	}
	if pool.is_empty() {
		return out;
	}
	let _ = core_ctx;
	pool.sort_by_key(|c| (Reverse(c.rank.id()), c.suit as u8));

	let mut suit_counts = [0usize; 4];
	let mut non_stone_ranks: Vec<Rank> = Vec::new();
	for c in &pool {
		if !c.is_stone() {
			suit_counts[c.suit as usize] += 1;
			non_stone_ranks.push(c.rank);
		}
	}
	let dom_si = (0..4).max_by_key(|&i| suit_counts[i]).unwrap_or(0);
	let dom_suit = Suit::ALL[dom_si];
	// Pick opposite-color and distinct suits so mixed hands never collapse to Flushes even under Smeared.
	let (opp1, same_alt, opp2) = match dom_suit {
		Suit::Spades => (Suit::Hearts, Suit::Clubs, Suit::Diamonds),
		Suit::Clubs => (Suit::Diamonds, Suit::Spades, Suit::Hearts),
		Suit::Hearts => (Suit::Spades, Suit::Diamonds, Suit::Clubs),
		Suit::Diamonds => (Suit::Clubs, Suit::Hearts, Suit::Spades),
	};
	let mixed_suits = [dom_suit, opp1, same_alt, opp2, dom_suit];

	non_stone_ranks.sort_by_key(|r| r.id());
	let med_rank = if non_stone_ranks.is_empty() {
		Rank::Nine
	} else {
		non_stone_ranks[non_stone_ranks.len() / 2]
	};
	let hi_rank = if non_stone_ranks.is_empty() {
		Rank::Queen
	} else {
		non_stone_ranks[(non_stone_ranks.len() * 3) / 4]
	};
	let sec_rank = if med_rank == Rank::Seven { Rank::Five } else { Rank::Seven };
	let psychic = g.blind.active(BlindKind::Psychic);

	let mk = |idx: u32, rank: Rank, suit: Suit| PlayingCard::new(998_000 + idx, suit, rank);
	// Choose spaced non-conflicting ranks for Psychic 5-card padding.
	let spacer_pool = [Rank::Ace, Rank::Ten, Rank::Six, Rank::Two];

	let dummy_held: Vec<&PlayingCard> = Vec::new();
	let mut played_cards: Vec<PlayingCard> = Vec::with_capacity(5);

	for (hti, ht) in HandType::ALL.into_iter().enumerate() {
		let min_c = if psychic { 5 } else { 1 };
		if debuffs_play(&g.blind, min_c, ht) {
			out[hti] = 0.0;
			continue;
		}
		played_cards.clear();
		match ht {
			HandType::HighCard => {
				if psychic {
					let ranks = [hi_rank, Rank::Jack, Rank::Eight, Rank::Five, Rank::Two];
					for (i, &r) in ranks.iter().enumerate() {
						let rr = if i > 0 && r == hi_rank { Rank::Nine } else { r };
						played_cards.push(mk(u32::try_from(i).unwrap_or(0), rr, mixed_suits[i]));
					}
				} else {
					played_cards.push(mk(0, hi_rank, dom_suit));
				}
			}
			HandType::Pair => {
				played_cards.push(mk(0, med_rank, mixed_suits[0]));
				played_cards.push(mk(1, med_rank, mixed_suits[1]));
			}
			HandType::TwoPair => {
				played_cards.push(mk(0, med_rank, mixed_suits[0]));
				played_cards.push(mk(1, med_rank, mixed_suits[1]));
				played_cards.push(mk(2, sec_rank, mixed_suits[2]));
				played_cards.push(mk(3, sec_rank, mixed_suits[3]));
			}
			HandType::ThreeOfAKind => {
				played_cards.push(mk(0, med_rank, mixed_suits[0]));
				played_cards.push(mk(1, med_rank, mixed_suits[1]));
				played_cards.push(mk(2, med_rank, mixed_suits[2]));
			}
			HandType::Straight => {
				for (i, r) in [Rank::Ten, Rank::Nine, Rank::Eight, Rank::Seven, Rank::Six].into_iter().enumerate() {
					played_cards.push(mk(u32::try_from(i).unwrap_or(0), r, mixed_suits[i]));
				}
			}
			HandType::Flush => {
				for (i, r) in [Rank::Ace, Rank::Jack, Rank::Eight, Rank::Five, Rank::Two].into_iter().enumerate() {
					played_cards.push(mk(u32::try_from(i).unwrap_or(0), r, dom_suit));
				}
			}
			HandType::FullHouse => {
				played_cards.push(mk(0, med_rank, mixed_suits[0]));
				played_cards.push(mk(1, med_rank, mixed_suits[1]));
				played_cards.push(mk(2, med_rank, mixed_suits[2]));
				played_cards.push(mk(3, sec_rank, mixed_suits[3]));
				played_cards.push(mk(4, sec_rank, mixed_suits[4]));
			}
			HandType::FourOfAKind => {
				for i in 0..4 {
					played_cards.push(mk(u32::try_from(i).unwrap_or(0), med_rank, mixed_suits[i]));
				}
			}
			HandType::StraightFlush => {
				for (i, r) in [Rank::Ten, Rank::Nine, Rank::Eight, Rank::Seven, Rank::Six].into_iter().enumerate() {
					played_cards.push(mk(u32::try_from(i).unwrap_or(0), r, dom_suit));
				}
			}
			HandType::FiveOfAKind => {
				for i in 0..5 {
					played_cards.push(mk(u32::try_from(i).unwrap_or(0), med_rank, mixed_suits[i]));
				}
			}
			HandType::FlushHouse => {
				for i in 0..3 {
					played_cards.push(mk(u32::try_from(i).unwrap_or(0), med_rank, dom_suit));
				}
				played_cards.push(mk(3, sec_rank, dom_suit));
				played_cards.push(mk(4, sec_rank, dom_suit));
			}
			HandType::FlushFive => {
				for i in 0..5 {
					played_cards.push(mk(u32::try_from(i).unwrap_or(0), med_rank, dom_suit));
				}
			}
		}
		if psychic && played_cards.len() < 5 {
			for &sr in &spacer_pool {
				if played_cards.len() >= 5 {
					break;
				}
				if !played_cards.iter().any(|c| c.rank == sr) {
					let idx = played_cards.len();
					played_cards.push(mk(u32::try_from(idx).unwrap_or(0), sr, mixed_suits[idx]));
				}
			}
		}

		let played_refs: Vec<&PlayingCard> = played_cards.iter().collect();
		let fe = senv.eval_in_game(g, &played_refs, &dummy_held, false);
		let lvl = senv.hands[ht];
		let floor_sc = lvl.chips * lvl.mult;
		out[hti] = if fe.debuffed_hand {
			0.0
		} else {
			fe.expected_score.max(floor_sc)
		};
	}
	out
}

/// Evaluates best natural playable subsets inside a drawn hand `hand_cards` fast.
fn best_play_in_drawn_hand(
	g: &Game, senv: &ScoreEnv, hand_cards: &[&PlayingCard], hide_face_down: bool, need: f64,
) -> (f64, f64) {
	let n = hand_cards.len().min(10);
	if n == 0 {
		return (0.0, 0.0);
	}
	let mut best_exp = 0.0f64;
	let mut best_min = 0.0f64;
	let psychic = g.blind.active(BlindKind::Psychic);

	// Exhaustively inspect all 1..=5 card subsets via lowest-set-bit skip (handles up to 10-card Painted hands cleanly).
	let mut played = Vec::with_capacity(5);
	let mut held = Vec::with_capacity(n);
	let all = (1u32 << n) - 1;
	let mut mask_bits: u32 = 1;
	loop {
		let cnt = mask_bits.count_ones() as usize;
		if cnt > 5 {
			match mask_bits.checked_add(mask_bits & mask_bits.wrapping_neg()) {
				Some(next) if next <= all => {
					mask_bits = next;
					continue;
				}
				_ => break,
			}
		}
		if !(psychic && cnt < 5) {
			played.clear();
			held.clear();
			for (i, &c) in hand_cards.iter().enumerate().take(n) {
				if ((mask_bits >> i) & 1) != 0 {
					played.push(c);
				} else {
					held.push(c);
				}
			}
			let fe = senv.eval_in_game(g, &played, &held, hide_face_down);
			if !fe.debuffed_hand {
				if fe.min_score >= need && need > 0.0 {
					return (fe.expected_score.max(best_exp), fe.min_score);
				}
				if fe.expected_score > best_exp {
					best_exp = fe.expected_score;
					best_min = best_min.max(fe.min_score);
				}
			}
		}
		if mask_bits == all {
			break;
		}
		mask_bits += 1;
	}
	(best_exp, best_min)
}

/// Checks if discarding `D` (strictly disjoint from locked `best_lethal`) earns
/// positive free econ/scaling EV with zero survival risk.
#[must_use]
pub fn find_safe_farm_discard_when_lethal(
	g: &Game, senv: &ScoreEnv, kd: &KnownDeck, best_lethal: &PlayCand, hide_face_down: bool,
	w: &CombatEconWeights,
) -> Option<DiscardCand> {
	if g.round.discards_left <= 0.0 || g.blind.active(BlindKind::FinalBell) {
		return None;
	}
	if g.areas.deck.is_empty() && g.round.hands_left <= 1.0 && !g.areas.has_joker(Joker::Trading) {
		return None;
	}
	let nh = g.areas.hand.cards.len().min(MAX_HAND);
	if nh == 0 {
		return None;
	}
	let need = (g.blind.chips - g.round.chips).max(0.0);
	let has_mail = !senv.has_hidden_joker && g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::Mail));
	let has_burnt = !senv.has_hidden_joker && g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::Burnt));
	let has_trading = !senv.has_hidden_joker && g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::Trading));
	let has_yorick = !senv.has_hidden_joker && g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::Yorick));
	let has_castle = !senv.has_hidden_joker && g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::Castle));
	let has_hit_road = !senv.has_hidden_joker && g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::HitTheRoad));
	let has_green = !senv.has_hidden_joker && g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::GreenJoker));
	let has_ramen = !senv.has_hidden_joker && g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::Ramen));
	let has_banner = !senv.has_hidden_joker && g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::Banner));
	let has_delayed_grat = !senv.has_hidden_joker && g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::DelayedGrat));
	let has_faceless = !senv.has_hidden_joker && g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::Faceless));
	let has_baron = !senv.has_hidden_joker && g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::Baron));
	let has_stm = !senv.has_hidden_joker && g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::ShootTheMoon));
	let has_mime = !senv.has_hidden_joker && g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::Mime));
	let has_purple_seal = g.areas.hand.cards.iter().enumerate().take(nh).any(|(i, c)| {
		!best_lethal.mask.contains(i)
			&& !(hide_face_down && c.core.face_down)
			&& !c.core.debuff
			&& c.seal == Some(Seal::Purple)
	});

	if !has_mail && !has_burnt && !has_trading && !has_yorick && !has_castle && !has_hit_road && !has_faceless && !has_purple_seal {
		return None;
	}

	let n_copiers = g
		.areas
		.jokers
		.iter()
		.filter(|j| !j.core.debuff && matches!(j.joker(), Some(Joker::Blueprint | Joker::Brainstorm)))
		.count();
	let copier_mult = 1.0 + num::float(n_copiers);

	let mut legal = Vec::new();
	g.legal_actions(&mut legal);
	let scenarios = Scenarios::new(g, 1);
	let mut scratch = Scratch::default();

	let mut best_farm: Option<DiscardCand> = None;
	let mut tried = 0usize;

	for &act in &legal {
		let Action::Discard(dm) = act else {
			continue;
		};
		if !dm.fits(nh) || (dm.bits() & best_lethal.mask.bits()) != 0 {
			continue;
		}
		if dm.len() == nh && g.areas.deck.is_empty() {
			continue;
		}
		let (econ_gain, scale_gain, lost_cost, any_special) = eval_discard_side_effects(
			g,
			senv,
			dm,
			nh,
			hide_face_down,
			w,
			has_mail,
			has_burnt,
			has_trading,
			has_yorick,
			has_castle,
			has_hit_road,
			has_green,
			has_ramen,
			has_banner,
			has_delayed_grat,
			has_faceless,
			has_baron,
			has_stm,
			has_mime,
			copier_mult,
		);
		if !any_special {
			continue;
		}
		let net_ev = econ_gain + scale_gain - lost_cost;
		if net_ev <= 0.002 {
			continue;
		}
		tried += 1;
		if tried > 128 {
			break;
		}

		// Death-proof check: simulate `best_lethal` after removing `D`, lowering discards_left by 1,
		// and conservatively applying Ramen loss & non-black filler if deck can break Blackboard.
		let copy = scratch.copy(scenarios.view(0), scenarios.alt(0));
		copy.round.discards_left = (copy.round.discards_left - 1.0).max(0.0);
		if has_ramen {
			for jc in &mut copy.areas.jokers {
				if jc.is_joker(Joker::Ramen) {
					jc.ab.x_mult = (jc.ab.x_mult - 0.01 * num::float(dm.len())).max(1.0);
				}
			}
		}
		// Remove discarded indices from hand while tracking original `best_lethal.ordered` cards by id.
		let lethal_ids: Vec<u32> = best_lethal
			.ordered
			.iter()
			.map(|&i| copy.areas.hand.cards[i].core.id)
			.collect();
		let mut keep_cards = Vec::with_capacity(nh);
		for (i, c) in copy.areas.hand.cards.iter().enumerate() {
			if !dm.contains(i) {
				keep_cards.push(c.clone());
			}
		}
		// Add worst-case debuffed filler cards (only break Blackboard if unseen deck actually contains non-black cards).
		let all_unseen_black = kd.cards.iter().all(|c| c.is_black(senv.has_smeared));
		let filler_suit = if all_unseen_black { Suit::Spades } else { Suit::Hearts };
		let draw_n = KnownDeck::next_draw_count(g, nh, dm.len(), true);
		for d_i in 0..draw_n {
			let mut junk = PlayingCard::new(999_000 + u32::try_from(d_i).unwrap_or(0), filler_suit, Rank::Two);
			junk.core.debuff = true;
			keep_cards.push(junk);
		}
		copy.areas.hand.cards = keep_cards;
		let new_order: Vec<usize> = lethal_ids
			.iter()
			.filter_map(|&id| copy.areas.hand.cards.iter().position(|c| c.core.id == id))
			.collect();
		if new_order.len() != lethal_ids.len() {
			continue;
		}
		let rm = apply_play_order_in_scratch(copy, &new_order);
		let Some(pr) = preview_in(copy, rm) else {
			continue;
		};
		let safe_score = if pr.score.is_nan() { 0.0 } else { pr.score };
		if safe_score < need {
			continue;
		}
		let _ = kd;
		let cand = DiscardCand {
			mask: dm,
			p_clear_1hand: 1.0,
			p_clear_multi: 1.0,
			expected_best_score: safe_score,
			econ_gain,
			scale_gain,
			lost_held_cost: lost_cost,
			j_combat: net_ev,
		};
		if best_farm.as_ref().is_none_or(|b| cand.j_combat > b.j_combat) {
			best_farm = Some(cand);
		}
	}

	best_farm
}

/// Evaluates legal discards via exact multivariate hypergeometric out-calculation +
/// shared CRN drawn-hand scoring on top finalists.
#[must_use]
pub fn evaluate_best_discard(
	g: &Game, senv: &ScoreEnv, kd: &KnownDeck, hide_face_down: bool, w: &CombatEconWeights,
) -> Option<DiscardCand> {
	if g.round.discards_left <= 0.0 {
		return None;
	}
	let nh = g.areas.hand.cards.len().min(MAX_HAND);
	if nh == 0 {
		return None;
	}
	let need = (g.blind.chips - g.round.chips).max(1.0);
	let hands_left = g.round.hands_left.max(1.0);
	let discards_left = g.round.discards_left.max(1.0);
	let per_hand_pace = need / hands_left;

	let has_mail = !senv.has_hidden_joker && g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::Mail));
	let has_burnt = !senv.has_hidden_joker && g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::Burnt));
	let has_trading = !senv.has_hidden_joker && g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::Trading));
	let has_yorick = !senv.has_hidden_joker && g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::Yorick));
	let has_castle = !senv.has_hidden_joker && g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::Castle));
	let has_hit_road = !senv.has_hidden_joker && g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::HitTheRoad));
	let has_green = !senv.has_hidden_joker && g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::GreenJoker));
	let has_ramen = !senv.has_hidden_joker && g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::Ramen));
	let has_banner = !senv.has_hidden_joker && g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::Banner));
	let has_delayed_grat = !senv.has_hidden_joker && g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::DelayedGrat));
	let has_faceless = !senv.has_hidden_joker && g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::Faceless));
	let has_baron = !senv.has_hidden_joker && g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::Baron));
	let has_stm = !senv.has_hidden_joker && g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::ShootTheMoon));
	let has_mime = !senv.has_hidden_joker && g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::Mime));
	let n_copiers = g
		.areas
		.jokers
		.iter()
		.filter(|j| !j.core.debuff && matches!(j.joker(), Some(Joker::Blueprint | Joker::Brainstorm)))
		.count();
	let copier_mult = 1.0 + num::float(n_copiers);

	let mut senv_after = senv.clone();
	senv_after.discards_left = (g.round.discards_left - 1.0).max(0.0);
	let typical_scores = estimate_typical_ht_scores(g, &senv_after, kd, nh, hide_face_down);

	struct Stage1 {
		mask: CardMask,
		draw_n: usize,
		p_analytic_1hand: f64,
		econ_gain: f64,
		scale_gain: f64,
		lost_cost: f64,
		stage1_score: f64,
	}

	let mut legal = Vec::new();
	g.legal_actions(&mut legal);
	let psychic = g.blind.active(BlindKind::Psychic);
	let mut hand_rank_cnt = [0usize; 16];
	for c in g.areas.hand.cards.iter().take(nh) {
		if !(hide_face_down && c.core.face_down) && !c.core.debuff && !c.is_stone() {
			hand_rank_cnt[usize::from(c.rank.id()).min(15)] += 1;
		}
	}
	let mut kept_refs: Vec<&PlayingCard> = Vec::with_capacity(nh);
	let mut stage1 = Vec::new();

	for &act in &legal {
		let Action::Discard(dm) = act else {
			continue;
		};
		if !dm.fits(nh) {
			continue;
		}
		if dm.len() == nh && g.areas.deck.is_empty() {
			continue;
		}
		if g.areas.deck.is_empty() && psychic && nh - dm.len() < 5 {
			continue;
		}
		let (econ_gain, scale_gain, mut lost_cost, any_special) = eval_discard_side_effects(
			g,
			senv,
			dm,
			nh,
			hide_face_down,
			w,
			has_mail,
			has_burnt,
			has_trading,
			has_yorick,
			has_castle,
			has_hit_road,
			has_green,
			has_ramen,
			has_banner,
			has_delayed_grat,
			has_faceless,
			has_baron,
			has_stm,
			has_mime,
			copier_mult,
		);
		if nh > 9 && dm.len() > 2 && dm.len() < 5 && stage1.len() >= 180 && !any_special {
			continue;
		}
		kept_refs.clear();
		let mut disc_rank_cnt = [0usize; 16];
		let mut kept_suit_cnt = [0usize; 4];
		for (idx, c) in g.areas.hand.cards.iter().enumerate().take(nh) {
			let visible = !(hide_face_down && c.core.face_down);
			if dm.contains(idx) {
				if visible && !c.core.debuff && !c.is_stone() {
					disc_rank_cnt[usize::from(c.rank.id()).min(15)] += 1;
				}
			} else if visible {
				kept_refs.push(c);
				if !c.core.debuff {
					for (si, s) in Suit::ALL.into_iter().enumerate() {
						if c.is_suit(s, SuitTest::Flush, senv.has_smeared) {
							kept_suit_cnt[si] += 1;
						}
					}
				}
			}
		}
		// Avoid splitting a made Pair/3oaK in half unless holding 4-to-a-Flush cleanly.
		if !kept_suit_cnt.iter().any(|&cnt| cnt >= 4) {
			let split_pen = (w.w_scale_tick * 2.5).max(0.020 * w.v0_clear);
			for r in 0..16 {
				if hand_rank_cnt[r] >= 2 && disc_rank_cnt[r] > 0 && disc_rank_cnt[r] < hand_rank_cnt[r] {
					lost_cost += split_pen * num::float(disc_rank_cnt[r]);
				}
			}
		}
		let draw_n = KnownDeck::next_draw_count(g, nh, dm.len(), true);
		let probs = kd.hand_completion_probs(
			&kept_refs,
			draw_n,
			senv.eval_flags.four_fingers,
			senv.eval_flags.shortcut,
			senv.has_smeared,
		);

		let mut p_analytic_1hand = 0.0f64;
		let mut p_analytic_pace = 0.0f64;
		let mut max_weighted_out = 0.0f64;
		for (hti, &p) in probs.iter().enumerate() {
			let sc = typical_scores[hti];
			if sc <= 0.0 {
				continue;
			}
			if sc >= need {
				p_analytic_1hand = p_analytic_1hand.max(p);
			}
			if sc >= per_hand_pace {
				p_analytic_pace = p_analytic_pace.max(p);
			}
			max_weighted_out = max_weighted_out.max(p * (sc / need).clamp(0.0, 1.5));
		}
		p_analytic_1hand = p_analytic_1hand.clamp(0.0, 1.0);
		p_analytic_pace = p_analytic_pace.clamp(0.0, 1.0);
		let s1 = p_analytic_1hand * 3.0 + p_analytic_pace * 1.5 + max_weighted_out + (econ_gain + scale_gain - lost_cost) * 4.0;
		stage1.push(Stage1 {
			mask: dm,
			draw_n,
			p_analytic_1hand,
			econ_gain,
			scale_gain,
			lost_cost,
			stage1_score: s1,
		});
		if stage1.len() >= MAX_DISCARD_STAGE1 && (!any_special || stage1.len() >= MAX_DISCARD_STAGE1 + 96) {
			break;
		}
	}

	if stage1.is_empty() {
		return None;
	}
	stage1.sort_by(|a, b| b.stage1_score.total_cmp(&a.stage1_score));

	// Select diverse finalists: top overall + 1-card + deep >=4-card + top 1-hand out + max econ/scale.
	let mut finalists: Vec<usize> = Vec::with_capacity(TOP_DISCARD_FINALISTS);
	for i in 0..stage1.len() {
		if finalists.len() < 8 {
			finalists.push(i);
		}
	}
	if !finalists.iter().any(|&fi| stage1[fi].mask.len() == 1)
		&& let Some(i1) = stage1.iter().position(|s| s.mask.len() == 1)
		&& finalists.len() < TOP_DISCARD_FINALISTS
	{
		finalists.push(i1);
	}
	if !finalists.iter().any(|&fi| stage1[fi].mask.len() >= 4)
		&& let Some(id) = stage1.iter().position(|s| s.mask.len() >= 4)
		&& finalists.len() < TOP_DISCARD_FINALISTS
	{
		finalists.push(id);
	}
	if let Some((ip, _)) = stage1
		.iter()
		.enumerate()
		.max_by(|a, b| a.1.p_analytic_1hand.total_cmp(&b.1.p_analytic_1hand))
		&& stage1[ip].p_analytic_1hand > 0.0
		&& !finalists.contains(&ip)
		&& finalists.len() < TOP_DISCARD_FINALISTS
	{
		finalists.push(ip);
	}
	let mut by_econ: Vec<usize> = (0..stage1.len()).collect();
	by_econ.sort_by(|&a, &b| {
		(stage1[b].econ_gain + stage1[b].scale_gain - stage1[b].lost_cost)
			.total_cmp(&(stage1[a].econ_gain + stage1[a].scale_gain - stage1[a].lost_cost))
	});
	// Also force-include an all-black-kept discard candidate when Blackboard is active.
	let has_blackboard = !senv.has_hidden_joker
		&& g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::Blackboard));
	if has_blackboard && finalists.len() < TOP_DISCARD_FINALISTS {
		let mut red_bits = 0u32;
		for (hi, c) in g.areas.hand.cards.iter().enumerate().take(nh) {
			if !(hide_face_down && c.core.face_down) && !c.is_black(senv.has_smeared) {
				red_bits |= 1u32 << hi;
			}
		}
		if red_bits != 0 && let Some(ib) = stage1.iter().position(|s| s.mask.bits() == red_bits) {
			if !finalists.contains(&ib) {
				finalists.push(ib);
			}
		}
	}
	for idx in by_econ {
		if finalists.len() >= TOP_DISCARD_FINALISTS {
			break;
		}
		if !finalists.contains(&idx) {
			finalists.push(idx);
		}
	}

	let seed_base = rng::FNV_OFFSET_BASIS
		^ u64::try_from(g.run.round).unwrap_or(0).wrapping_mul(0x517c_c1b7_2722_0a95);

	// Cache shared CRN draw index tables per unique `draw_n`.
	let mut draw_cache: [Option<(usize, Vec<Vec<usize>>)>; 6] = from_fn(|_| None);
	let mut best_cand: Option<DiscardCand> = None;

	for fi in finalists {
		let s1 = &stage1[fi];
		let dn = s1.draw_n.min(kd.pop_len());
		let slot = dn.min(5);
		if draw_cache[slot].as_ref().is_none_or(|(cached_d, _)| *cached_d != dn) {
			let draws = if dn == 1 && kd.pop_len() <= 16 {
				(0..kd.pop_len()).map(|i| vec![i]).collect()
			} else {
				kd.sample_crn_draws(dn, DISCARD_CRN_SAMPLES, seed_base)
			};
			draw_cache[slot] = Some((dn, draws));
		}
		let draws = &draw_cache[slot].as_ref().expect("populated above").1;

		let mut sum_best = 0.0f64;
		let mut sum_pace = 0.0f64;
		let mut clears = 0usize;
		let n_samp = draws.len().max(1);
		let mut drawn_hand: Vec<&PlayingCard> = Vec::with_capacity(nh + dn);

		for draw_idxs in draws {
			drawn_hand.clear();
			for (hi, c) in g.areas.hand.cards.iter().enumerate().take(nh) {
				if !s1.mask.contains(hi) && !(hide_face_down && c.core.face_down) {
					drawn_hand.push(c);
				}
			}
			for &di in draw_idxs {
				drawn_hand.push(&kd.cards[di]);
			}
			let (exp_sc, min_sc) = best_play_in_drawn_hand(g, &senv_after, &drawn_hand, false, need);
			sum_best += exp_sc;
			if min_sc >= need {
				clears += 1;
			}
			sum_pace += (exp_sc / need).clamp(0.0, 1.0);
		}

		let mc_clear = num::float(clears) / num::float(n_samp);
		let mean_best = sum_best / num::float(n_samp);
		let mean_pace = sum_pace / num::float(n_samp);

		let p_1hand = if mc_clear <= 0.0 {
			(0.15 * s1.p_analytic_1hand).clamp(0.0, 0.12)
		} else {
			mc_clear.clamp(0.0, 1.0)
		};
		let rem_disc = (discards_left - 1.0).max(0.0);
		let eff_mean = if hands_left > 1.0 && discards_left >= 1.0 {
			mean_best * 0.85
		} else {
			mean_best
		};
		let p_multi = super::multi_hand_survival(p_1hand, eff_mean, need, hands_left, rem_disc);

		// Match exact post-clear hand count to Play evaluations, plus discard flexibility/Green Deck cost.
		let extra_after_miss = ((need - mean_best).max(1.0) / (0.65 * mean_best).max(1.0))
			.clamp(1.0, (hands_left - 1.0).max(1.0));
		let exp_hands_used = p_1hand + (1.0 - p_1hand) * (1.0 + extra_after_miss);
		let exp_saved_hands = (hands_left - exp_hands_used).max(0.0);
		let disc_flex_cost = if g.setup.back == Back::Green {
			w.w_dollar * 1.0
		} else {
			w.w_dollar * 0.35
		};
		let extras = s1.econ_gain + s1.scale_gain - s1.lost_cost + w.w_dollar * exp_saved_hands - disc_flex_cost;
		let j_combat = p_multi * w.v0_clear + p_multi * extras + 0.05 * mean_pace * w.v0_clear;

		let cand = DiscardCand {
			mask: s1.mask,
			p_clear_1hand: p_1hand,
			p_clear_multi: p_multi,
			expected_best_score: mean_best,
			econ_gain: s1.econ_gain,
			scale_gain: s1.scale_gain,
			lost_held_cost: s1.lost_cost,
			j_combat,
		};
		if best_cand.as_ref().is_none_or(|b| cand.j_combat > b.j_combat) {
			best_cand = Some(cand);
		}
	}

	best_cand
}
