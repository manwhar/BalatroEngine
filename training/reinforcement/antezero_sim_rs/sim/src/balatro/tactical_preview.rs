//! Neuro-symbolic tactical play & joker-order previews (`State::SelectingHand`).
//!
//! Computes exact in-round play evaluations across all 12 `HandType`s plus a
//! fast single-move joker-order oracle in Rust using [`Scenarios`] (visible
//! state only, zero RNG peeking) so the Policy gets exact arithmetic (`chips ×
//! mult × xMult`, lethal flags, econ/held-card trade-offs, and safe reorder
//! hints) at every combat decision.

use std::cmp::Ordering;

use super::hand_eval::MAX_HAND;
use super::order_mask::order_may_matter;
use crate::actions::Action;
use crate::card::{CardMask, Kind};
use crate::data::{BlindKind, Enhancement, HandType, Joker, Rank, Seal};
use crate::game::{Game, Scratch, State};
use crate::num;
use crate::obs::Scenarios;
use crate::obs::candidates::{Rough, kicker_plays, preview_in, rough_score};

/// Number of Balatro poker hand types (`HandType::ALL`, FlushFive .. HighCard).
pub const N_HAND_TYPES: usize = 12;
/// Features emitted per hand type in `play_preview`.
pub const PLAY_PREVIEW_F: usize = 8;
/// Number of floats in `tactical_ctx` (`8` scalars + `MAX_HAND` card mask bits).
pub const TACTICAL_CTX_F: usize = 8 + MAX_HAND;

/// Number of scenarios evaluated when a play or state depends on chance/hidden cards.
const TACTICAL_SAMPLES: usize = 4;
/// Maximum total play simulations per step across all hand types.
const MAX_TOTAL_SIM: usize = 12;
/// Minimum capped score ratio (each + 1) to report a joker reorder gain.
const MIN_REORDER_GAIN: f64 = 1.01;
/// Maximum jokers for which the exact single-move oracle runs.
const MAX_ORACLE_JOKERS: usize = 5;

#[derive(Clone, Copy, PartialEq, Eq)]
struct SideSummary {
	dollars_bits: u64,
	jokers: usize,
	consumables: usize,
	cards: usize,
}

#[derive(Clone, Copy)]
struct EvalCandidate {
	hand_type: usize,
	mask: CardMask,
	mean: f64,
	min: f64,
	p_clear: f64,
	chance: bool,
	econ_delta: f64,
	held_value: f64,
}

#[inline]
fn nan_to_zero(x: f64) -> f64 {
	if x.is_nan() { 0.0 } else { x }
}

/// Scores Econ/Planet/xMult value retained in hand outside `played_mask`
/// (`Gold`, `Blue Seal`, `Steel`, `Baron` Kings, `Shoot the Moon` Queens,
/// amplified by `Mime` and `Red Seal` retriggers).
fn held_card_value(g: &Game, nh: usize, played_mask: CardMask) -> f64 {
	let has_joker = |target: Joker| {
		g.areas
			.jokers
			.iter()
			.any(|j| !j.core.debuff && !j.core.face_down && j.kind == Kind::Joker(target))
	};
	let held_mult = if has_joker(Joker::Mime) { 2.0 } else { 1.0 };
	let has_baron = has_joker(Joker::Baron);
	let has_stm = has_joker(Joker::ShootTheMoon);
	let mut score = 0.0f64;
	for (i, c) in g.areas.hand.cards.iter().enumerate().take(nh) {
		if played_mask.contains(i) || c.core.face_down || c.core.debuff {
			continue;
		}
		let trig = held_mult + if c.seal == Some(Seal::Red) { 1.0 } else { 0.0 };
		if c.enhancement == Enhancement::Gold {
			score += 1.0 * trig;
		}
		if c.seal == Some(Seal::Blue) {
			score += 1.0 * held_mult;
		}
		if c.enhancement == Enhancement::Steel {
			score += 0.5 * trig;
		}
		if !c.is_stone() {
			if has_baron && c.rank == Rank::King {
				score += 0.75 * trig;
			} else if has_stm && c.rank == Rank::Queen {
				score += 0.35 * trig;
			}
		}
	}
	(score / 5.0).clamp(0.0, 2.0)
}

/// Conservative check for whether playing a hand can change `$` during `preview_hand`,
/// allowing non-econ rounds to skip expensive full-chain `preview_hand` rollouts.
fn may_change_dollars_on_play(g: &Game, nh: usize) -> bool {
	if g.blind.kind == Some(BlindKind::Tooth) {
		return true;
	}
	if g.areas.hand.cards.iter().take(nh).any(|c| {
		!c.core.debuff
			&& !c.core.face_down
			&& (c.seal == Some(Seal::Gold) || c.enhancement == Enhancement::Lucky)
	}) {
		return true;
	}
	g.areas.jokers.iter().any(|j| {
		!j.core.debuff
			&& matches!(
				j.kind,
				Kind::Joker(
					Joker::Business
						| Joker::RoughGem
						| Joker::Ticket
						| Joker::Matador
						| Joker::TodoList
						| Joker::ReservedParking
						| Joker::Blueprint
						| Joker::Brainstorm
				)
			)
	})
}

/// Evaluates full `preview_hand` side effects & cash delta on scenario 0.
fn side_and_econ(scratch: &mut Scratch, scenarios: &Scenarios<'_>, mask: CardMask, mv: Option<(usize, usize)>) -> (SideSummary, f64) {
	let view0 = scenarios.view(0);
	let dollars_before = view0.run.dollars;
	let copy = scratch.copy(view0, scenarios.alt(0));
	if let Some((from, to)) = mv {
		let j = copy.areas.jokers.remove(from);
		copy.areas.jokers.insert(to, j);
	}
	let _ = copy.preview_hand(mask);
	let econ = nan_to_zero(copy.run.dollars - dollars_before).clamp(-20.0, 50.0);
	let side = SideSummary {
		dollars_bits: copy.run.dollars.to_bits(),
		jokers: copy.areas.jokers.len(),
		consumables: copy.areas.consumables.len(),
		cards: copy.areas.hand.cards.len() + copy.areas.deck.len(),
	};
	(side, econ)
}

/// Shortlists up to `MAX_TOTAL_SIM` plays grouped by `HandType`: up to 2 distinct
/// scoring cores per present hand type (primary cores first, then secondary / kicker).
fn shortlist_per_hand_type(
	g: &Game,
	view: &Game,
	nh: usize,
) -> Vec<(usize, CardMask)> {
	let flags = view.areas.eval_flags();
	let mut legal = Vec::new();
	g.legal_actions(&mut legal);

	let mut by_type: [Vec<Rough>; N_HAND_TYPES] = std::array::from_fn(|_| Vec::new());
	for &a in &legal {
		let Action::Play(mask) = a else {
			continue;
		};
		if !mask.fits(nh) {
			continue;
		}
		let r = rough_score(&view.areas, &view.blind, &view.hands, mask, flags);
		if let Some((ht, _)) = r.core {
			by_type[ht as usize].push(r);
		}
	}

	let mut tier1: Vec<(usize, CardMask)> = Vec::with_capacity(N_HAND_TYPES);
	let mut tier2: Vec<(usize, CardMask)> = Vec::with_capacity(N_HAND_TYPES);
	let mut top_cores: Vec<CardMask> = Vec::with_capacity(N_HAND_TYPES);
	let mut seen_masks: Vec<CardMask> = Vec::with_capacity(MAX_TOTAL_SIM * 2);

	for (ht, group) in by_type.iter_mut().enumerate() {
		if group.is_empty() {
			continue;
		}
		group.sort_by(|a, b| {
			b.estimate
				.total_cmp(&a.estimate)
				.then(a.mask.len().cmp(&b.mask.len()))
				.then(a.mask.cmp(&b.mask))
		});
		let mut first_core: Option<(crate::data::HandType, CardMask)> = None;
		let mut picked = 0usize;
		for r in group.iter() {
			if r.core != first_core && !seen_masks.contains(&r.mask) {
				seen_masks.push(r.mask);
				if picked == 0 {
					first_core = r.core;
					tier1.push((ht, r.mask));
					top_cores.push(r.mask);
				} else {
					tier2.push((ht, r.mask));
				}
				picked += 1;
				if picked >= 2 {
					break;
				}
			}
		}
	}

	// Ensure solo un-debuffed 6 enters tier2 on Hand 1 when Sixth Sense is active.
	if g.round.hands_played < 0.5
		&& g.areas
			.jokers
			.iter()
			.any(|j| !j.core.debuff && !j.core.face_down && j.kind == Kind::Joker(Joker::SixthSense))
		&& let Some((six_idx, _)) = view
			.areas
			.hand
			.cards
			.iter()
			.enumerate()
			.take(nh)
			.find(|(_, c)| !c.core.face_down && !c.core.debuff && !c.is_stone() && c.rank == Rank::Six)
	{
		let six_mask = CardMask::from_bits(1u32 << six_idx);
		if !seen_masks.contains(&six_mask) && legal.contains(&Action::Play(six_mask)) {
			seen_masks.push(six_mask);
			tier2.insert(0, (HandType::HighCard as usize, six_mask));
		}
	}

	// Sort top cores descending by hand type importance / rough order so kicker plays align.
	for km in kicker_plays(&view.areas, &top_cores[..top_cores.len().min(6)], nh) {
		if !seen_masks.contains(&km) && legal.contains(&Action::Play(km)) {
			let r = rough_score(&view.areas, &view.blind, &view.hands, km, flags);
			if let Some((ht, _)) = r.core {
				seen_masks.push(km);
				tier2.push((ht as usize, km));
			}
		}
	}

	let mut out = tier1;
	for item in tier2 {
		if out.len() >= MAX_TOTAL_SIM {
			break;
		}
		out.push(item);
	}
	out.truncate(MAX_TOTAL_SIM);
	out
}

/// Evaluates `best_mask` under single joker move `(from, to)` across `Scenarios`.
fn eval_moved_play(
	scratch: &mut Scratch,
	scenarios: &Scenarios<'_>,
	mask: CardMask,
	mv: (usize, usize),
	is_chance: bool,
) -> Option<(f64, f64)> {
	let n_eval = if is_chance { TACTICAL_SAMPLES } else { 1 };
	let mut sum = 0.0f64;
	let mut min_s = f64::INFINITY;
	let mut count = 0usize;
	for k in 0..n_eval {
		let copy = scratch.copy(scenarios.view(k), scenarios.alt(k));
		let j = copy.areas.jokers.remove(mv.0);
		copy.areas.jokers.insert(mv.1, j);
		if let Some(p) = preview_in(copy, mask) {
			let s = nan_to_zero(p.score);
			sum += s;
			min_s = min_s.min(s);
			count += 1;
		}
	}
	if count == 0 {
		None
	} else {
		Some((sum / num::float(count), min_s))
	}
}

/// Writes `[N_HAND_TYPES * PLAY_PREVIEW_F]` per-hand-type preview features and
/// `[TACTICAL_CTX_F]` global tactical context + best-play card mask bits.
///
/// When `hide_face_down` is set and any joker lies face down, emits zeros so
/// previews never leak hidden joker identities (matching `obs::hidden_scoring_state`).
pub(super) fn write_tactical_preview(
	g: &Game,
	hide_face_down: bool,
	play_out: &mut [f32],
	ctx_out: &mut [f32],
) {
	play_out[..N_HAND_TYPES * PLAY_PREVIEW_F].fill(0.0);
	ctx_out[..TACTICAL_CTX_F].fill(0.0);

	if g.flow.state != State::SelectingHand || g.is_terminal() {
		return;
	}
	if hide_face_down && g.areas.jokers.iter().any(|j| j.core.face_down) {
		return;
	}

	let nh = g.areas.hand.cards.len().min(MAX_HAND);
	if nh == 0 {
		return;
	}

	let scenarios = Scenarios::new(g, TACTICAL_SAMPLES);
	let shortlist = shortlist_per_hand_type(g, scenarios.view(0), nh);
	if shortlist.is_empty() {
		return;
	}

	let need = nan_to_zero(g.blind.chips - g.round.chips).max(0.0);
	let mut scratch = Scratch::default();

	// Scenario 0 evaluation for every shortlisted play; keep best candidate per HandType.
	let mut best_s0: [Option<(CardMask, f64, bool)>; N_HAND_TYPES] = [None; N_HAND_TYPES];
	for &(ht, mask) in &shortlist {
		let Some(p0) = preview_in(scratch.copy(scenarios.view(0), scenarios.alt(0)), mask) else {
			continue;
		};
		let s0 = nan_to_zero(p0.score);
		let chance = p0.chance || scenarios.hidden();
		let replace = match best_s0[ht] {
			None => true,
			Some((_, prev_s0, _)) => s0 > prev_s0,
		};
		if replace {
			best_s0[ht] = Some((mask, s0, chance));
		}
	}

	let mut candidates: [Option<EvalCandidate>; N_HAND_TYPES] = [None; N_HAND_TYPES];
	let mut n_lethal = 0usize;
	let has_econ = may_change_dollars_on_play(scenarios.view(0), nh);

	for ht in 0..N_HAND_TYPES {
		let Some((mask, s0, chance)) = best_s0[ht] else {
			continue;
		};
		let mut scores = [s0; TACTICAL_SAMPLES];
		let mut sampled = 1usize;
		if chance {
			for k in 1..TACTICAL_SAMPLES {
				if let Some(pk) = preview_in(scratch.copy(scenarios.view(k), scenarios.alt(k)), mask) {
					scores[sampled] = nan_to_zero(pk.score);
					sampled += 1;
				}
			}
		}
		let mean = scores[..sampled].iter().sum::<f64>() / num::float(sampled);
		let min = scores[..sampled].iter().copied().fold(f64::INFINITY, f64::min);
		let p_clear = if need > 0.0 {
			num::float(scores[..sampled].iter().filter(|&&s| s >= need).count()) / num::float(sampled)
		} else {
			1.0
		};
		let lethal = need > 0.0 && min >= need;
		if lethal {
			n_lethal += 1;
		}
		let econ_delta = if has_econ {
			side_and_econ(&mut scratch, &scenarios, mask, None).1
		} else {
			0.0
		};
		let held_value = held_card_value(g, nh, mask);

		let row = &mut play_out[ht * PLAY_PREVIEW_F..(ht + 1) * PLAY_PREVIEW_F];
		row[0] = 1.0;
		row[1] = num::feat(mean.max(0.0).ln_1p());
		row[2] = num::feat((mean / need.max(1.0)).clamp(0.0, 4.0));
		row[3] = if lethal { 1.0 } else { 0.0 };
		row[4] = num::feat(p_clear.clamp(0.0, 1.0));
		row[5] = 0.0;
		row[6] = num::feat(econ_delta);
		row[7] = num::feat(held_value);

		candidates[ht] = Some(EvalCandidate {
			hand_type: ht,
			mask,
			mean,
			min,
			p_clear,
			chance,
			econ_delta,
			held_value,
		});
	}

	// Pick overall best play across the 12 hand types.
	let mut best_cand: Option<EvalCandidate> = None;
	for c in candidates.into_iter().flatten() {
		let replace = match best_cand {
			None => true,
			Some(prev) => cmp_candidates(&c, &prev, need) == Ordering::Greater,
		};
		if replace {
			best_cand = Some(c);
		}
	}

	let Some(best) = best_cand else {
		return;
	};

	let any_lethal = n_lethal > 0;
	ctx_out[0] = if any_lethal { 1.0 } else { 0.0 };
	ctx_out[1] = num::feat((best.mean / need.max(1.0)).clamp(0.0, 4.0));
	ctx_out[2] = num::feat(best.mean.max(0.0).ln_1p());
	ctx_out[6] = num::feat(num::float(best.hand_type + 1) / num::float(N_HAND_TYPES));
	ctx_out[7] = num::feat(num::float(n_lethal) / num::float(N_HAND_TYPES));
	for i in best.mask.indices() {
		if i < MAX_HAND {
			ctx_out[8 + i] = 1.0;
		}
	}

	// Exact single-move joker-order oracle with utility-copying guardrail.
	let nj = g.areas.jokers.len();
	if need > 0.0
		&& best.min < need
		&& (2..=MAX_ORACLE_JOKERS).contains(&nj)
		&& !g.areas.jokers.iter().any(|j| j.core.face_down)
		&& order_may_matter(g)
	{
		let curr_capped = best.mean.min(need);
		let mut top_move: Option<((usize, usize), f64, f64)> = None;
		for from in 0..nj {
			for to in 0..nj {
				if to == from || to + 1 == from {
					continue;
				}
				if let Some((m_mean, m_min)) = eval_moved_play(
					&mut scratch,
					&scenarios,
					best.mask,
					(from, to),
					best.chance,
				) {
					let m_capped = m_mean.min(need);
					if (m_capped + 1.0) / (curr_capped + 1.0) >= MIN_REORDER_GAIN {
						let better = match top_move {
							None => true,
							Some((_, prev_cap, _)) => m_capped > prev_cap,
						};
						if better {
							top_move = Some(((from, to), m_capped, m_min));
						}
					}
				}
			}
		}

		if let Some((mv, m_capped, m_min)) = top_move {
			let (base_side, _) = side_and_econ(&mut scratch, &scenarios, best.mask, None);
			let (moved_side, _) = side_and_econ(&mut scratch, &scenarios, best.mask, Some(mv));
			if moved_side == base_side {
				let gain_log = ((m_capped + 1.0) / (curr_capped + 1.0))
					.ln()
					.clamp(0.0, 4.0);
				let gain_f = num::feat(gain_log);
				play_out[best.hand_type * PLAY_PREVIEW_F + 5] = gain_f;
				ctx_out[4] = gain_f;
				if m_min >= need {
					ctx_out[3] = 1.0;
				}
			} else {
				ctx_out[5] = 1.0;
			}
		}
	}
}

fn cmp_candidates(a: &EvalCandidate, b: &EvalCandidate, need: f64) -> Ordering {
	let a_lethal = need > 0.0 && a.min >= need;
	let b_lethal = need > 0.0 && b.min >= need;
	a_lethal
		.cmp(&b_lethal)
		.then((a.p_clear >= 1.0 - 1e-9).cmp(&(b.p_clear >= 1.0 - 1e-9)))
		.then_with(|| {
			if a_lethal && b_lethal {
				let va = a.held_value + 0.05 * a.econ_delta;
				let vb = b.held_value + 0.05 * b.econ_delta;
				va.total_cmp(&vb).then_with(|| a.mean.total_cmp(&b.mean))
			} else {
				a.p_clear
					.total_cmp(&b.p_clear)
					.then_with(|| a.mean.total_cmp(&b.mean))
			}
		})
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::data::{Back, Joker, Rank, Suit};
	use crate::inject::Inject;
	use crate::Stake;

	fn zero_bufs() -> (Vec<f32>, Vec<f32>) {
		(
			vec![0.0; N_HAND_TYPES * PLAY_PREVIEW_F],
			vec![0.0; TACTICAL_CTX_F],
		)
	}

	#[test]
	fn non_combat_states_emit_exact_zeros() {
		let mut g = Game::new_run("TAC_NONCOMBAT", Back::Red, Stake::White);
		assert_eq!(g.flow.state, State::BlindSelect);
		let (mut pp, mut tc) = zero_bufs();
		write_tactical_preview(&g, true, &mut pp, &mut tc);
		assert!(pp.iter().all(|&x| x == 0.0));
		assert!(tc.iter().all(|&x| x == 0.0));

		// Beat round 1 and enter shop -> still zeros.
		g.step(Action::SelectBlind).unwrap();
		g.blind.chips = 1.0;
		g.step(Action::Play(CardMask::from_bits(1))).unwrap();
		g.step(Action::CashOut).unwrap();
		assert_eq!(g.flow.state, State::Shop);
		pp.fill(9.0);
		tc.fill(9.0);
		write_tactical_preview(&g, true, &mut pp, &mut tc);
		assert!(pp.iter().all(|&x| x == 0.0));
		assert!(tc.iter().all(|&x| x == 0.0));
	}

	#[test]
	fn detects_guaranteed_lethal_and_card_mask() {
		let mut g = Game::new_run("TAC_LETHAL", Back::Red, Stake::White);
		g.step(Action::SelectBlind).unwrap();
		g.blind.chips = 20.0; // Low blind so a single high card/pair cleanly clears it
		let (mut pp, mut tc) = zero_bufs();
		write_tactical_preview(&g, true, &mut pp, &mut tc);

		assert_eq!(tc[0], 1.0, "any_guaranteed_lethal should be 1.0");
		assert!(tc[1] >= 1.0, "best_overall_ratio should be >= 1.0");
		assert!(tc[7] > 0.0, "n_lethal_hand_types fraction should be > 0");
		let mask_bits: usize = tc[8..].iter().filter(|&&v| v == 1.0).count();
		assert!((1..=5).contains(&mask_bits), "best play mask should select 1..5 cards, got {mask_bits}");
		assert!(pp.iter().all(|x| x.is_finite()) && tc.iter().all(|x| x.is_finite()));
	}

	#[test]
	fn non_lethal_reports_zero_lethal_flag() {
		let mut g = Game::new_run("TAC_NONLETHAL", Back::Red, Stake::White);
		g.step(Action::SelectBlind).unwrap();
		g.blind.chips = 1_000_000_000.0;
		let (mut pp, mut tc) = zero_bufs();
		write_tactical_preview(&g, true, &mut pp, &mut tc);

		assert_eq!(tc[0], 0.0, "unreachable blind must not report lethal");
		assert_eq!(tc[7], 0.0);
		assert!(tc[2] > 0.0, "best_overall_log must still be positive");
		for ht in 0..N_HAND_TYPES {
			assert_eq!(pp[ht * PLAY_PREVIEW_F + 3], 0.0);
		}
	}

	#[test]
	fn reorder_oracle_detects_xmult_before_plus_mult_gain() {
		let mut g = Game::new_run("TAC_ORDER", Back::Red, Stake::White);
		// Put xMult FIRST and +mult SECOND (suboptimal order: (+4)*3 < (base + 4)*3).
		g.inject(Inject::joker(Joker::Cavendish));
		g.inject(Inject::joker(Joker::Joker));
		g.step(Action::SelectBlind).unwrap();
		// Put an Ace high card first and make blind slightly above current score so reorder helps.
		g.areas.hand.cards[0].rank = Rank::Ace;
		g.areas.hand.cards[0].suit = Suit::Spades;
		g.blind.chips = 10_000.0;

		let (mut pp, mut tc) = zero_bufs();
		write_tactical_preview(&g, true, &mut pp, &mut tc);
		assert!(
			tc[4] > 0.0,
			"Moving Joker (+4 mult) before Cavendish (x3) must report positive reorder_best_gain_log, got {}",
			tc[4]
		);
		let any_row_gain = (0..N_HAND_TYPES).any(|h| pp[h * PLAY_PREVIEW_F + 5] > 0.0);
		assert!(any_row_gain);
	}

	#[test]
	fn face_down_cards_and_jokers_stay_finite_and_deterministic() {
		let mut g = Game::new_run("TAC_FACEDOWN", Back::Red, Stake::White);
		g.inject(Inject::joker(Joker::Joker));
		g.inject(Inject::joker(Joker::Cavendish));
		g.step(Action::SelectBlind).unwrap();
		g.areas.hand.cards[0].core.face_down = true;
		g.areas.hand.cards[1].core.face_down = true;
		for j in &mut g.areas.jokers {
			j.core.face_down = true;
		}
		let (mut pp1, mut tc1) = zero_bufs();
		let (mut pp2, mut tc2) = zero_bufs();
		write_tactical_preview(&g, false, &mut pp1, &mut tc1);
		write_tactical_preview(&g, false, &mut pp2, &mut tc2);
		assert_eq!(pp1, pp2);
		assert_eq!(tc1, tc2);
		assert_eq!(tc1[4], 0.0, "Face-down jokers must not leak reorder oracle");
		assert!(pp1.iter().all(|x| x.is_finite()) && tc1.iter().all(|x| x.is_finite()));

		write_tactical_preview(&g, true, &mut pp1, &mut tc1);
		assert!(pp1.iter().all(|&x| x == 0.0));
		assert!(tc1.iter().all(|&x| x == 0.0));
	}

	#[test]
	fn held_value_accounts_for_baron_king_and_mime() {
		let mut g = Game::new_run("TAC_HELD", Back::Red, Stake::White);
		g.inject(Inject::joker(Joker::Baron));
		g.inject(Inject::joker(Joker::Mime));
		g.step(Action::SelectBlind).unwrap();
		g.areas.hand.cards[0].rank = Rank::Ace;
		g.areas.hand.cards[1].rank = Rank::King;
		g.areas.hand.cards[1].seal = Some(Seal::Red);
		let v_with_baron = held_card_value(&g, g.areas.hand.cards.len(), CardMask::from_bits(1));
		let v_playing_king = held_card_value(&g, g.areas.hand.cards.len(), CardMask::from_bits(2));
		assert!(
			v_with_baron > v_playing_king,
			"Holding Red-Seal King with Baron+Mime ({v_with_baron}) must outweigh holding only Ace ({v_playing_king})"
		);
	}

	#[test]
	fn sixth_sense_shortlists_solo_six_on_hand_one() {
		let mut g = Game::new_run("TAC_SIXTH", Back::Red, Stake::White);
		g.inject(Inject::joker(Joker::SixthSense));
		g.step(Action::SelectBlind).unwrap();
		for c in &mut g.areas.hand.cards {
			c.rank = Rank::Two;
			c.suit = Suit::Spades;
		}
		g.areas.hand.cards[0].rank = Rank::Ace;
		g.areas.hand.cards[1].rank = Rank::King;
		g.areas.hand.cards[2].rank = Rank::Queen;
		g.areas.hand.cards[3].rank = Rank::Six;
		let nh = g.areas.hand.cards.len().min(MAX_HAND);
		let sl = shortlist_per_hand_type(&g, &g, nh);
		let has_solo_six = sl.iter().any(|&(_, m)| m == CardMask::from_bits(1u32 << 3));
		assert!(has_solo_six, "Sixth Sense shortlist should include solo 6 on Hand 1");
	}
}
