//! Phase E1.5 / E2 tactical play & joker-order solver (`State::SelectingHand`,
//! `BlindSelect`, and `Shop` exit utility swaps).

use std::array::from_fn;
use std::cmp::Ordering;

use crate::actions::Action;
use crate::balatro::{
	ACT_DISCARD, ACT_END_SHOP, ACT_PLAY, ACT_PLAY_HAND, ACT_SELECT_BLIND, CoreCtx, HS_ANY,
	MAX_HAND, MAX_PICKS, N_HANDS, core_ctx, core_rule, order_may_matter,
};
use crate::card::{CardMask, PlayingCard, SuitTest};
use crate::data::{BlindKind, Edition, Enhancement, HandType, Joker, Rank, Seal, Suit};
use crate::game::{Game, Scratch};
use crate::hand_eval::{self, MAX_EVAL_CARDS};
use crate::num;
use crate::obs::Scenarios;
use crate::obs::candidates::preview_in;
use crate::round::debuffs_play;

use super::CombatEconWeights;
use super::fast_score::ScoreEnv;

const TACTICAL_SAMPLES: usize = 8;
const MAX_PREVIEW_FINALISTS: usize = 56;
const MIN_SCORE_REORDER_GAIN: f64 = 1.02;

/// Evaluated legal play candidate in `State::SelectingHand`.
#[derive(Clone, Debug)]
pub struct PlayCand {
	pub mask: CardMask,
	/// Card indices in optimal left-to-right play order (including forced cards).
	pub ordered: Vec<usize>,
	pub hand_type: HandType,
	pub mean_score: f64,
	pub min_score: f64,
	pub p_clear: f64,
	pub chance: bool,
	pub score_chance: bool,
	pub econ_delta: f64,
	pub end_round_econ: f64,
	pub held_value: f64,
	pub scale_delta: f64,
	pub glass_count: usize,
	pub resets_bus: bool,
	pub resets_obelisk: bool,
	pub jokers_order_picks: Option<[i32; MAX_PICKS]>,
	pub is_special_hand1: bool,
	/// Tie-break quality of kept non-played cards (high ranks, held pairs/flushes, cycle count).
	pub held_keep: f64,
}

pub(crate) fn eval_held_keep(
	g: &Game, senv: &ScoreEnv, held: &[&PlayingCard], n_played: usize, hide_face_down: bool,
) -> f64 {
	if g.round.hands_left < 1.5 {
		return 0.0;
	}
	let is_tooth = senv.blind_kind == Some(BlindKind::Tooth) && !senv.blind_disabled;
	let has_square = !senv.has_hidden_joker
		&& g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::Square));
	let mut suit_cnt = [0usize; 4];
	let mut rank_cnt = [0u8; 15];
	let mut rank_score = 0.0f64;
	for &c in held {
		if hide_face_down && c.core.face_down {
			continue;
		}
		if !c.is_stone() {
			rank_score += f64::from(c.rank.id()) * 0.0005;
			let r = c.rank.id() as usize;
			if r < rank_cnt.len() {
				rank_cnt[r] = rank_cnt[r].saturating_add(1);
			}
			for (si, &st) in Suit::ALL.iter().enumerate() {
				if c.is_suit(st, SuitTest::Flush, senv.has_smeared) {
					suit_cnt[si] += 1;
				}
			}
		}
	}
	let max_s = suit_cnt.into_iter().max().unwrap_or(0);
	let flush_keep = if max_s >= 4 {
		0.032
	} else if max_s == 3 {
		0.010
	} else {
		0.0
	};
	let mut pair_keep = 0.0f64;
	for &cnt in &rank_cnt {
		if cnt >= 3 {
			pair_keep += 0.050;
		} else if cnt == 2 {
			pair_keep += 0.022;
		}
	}
	let cycle_cnt = if !has_square && !is_tooth {
		num::float(n_played) * 0.004
	} else {
		0.0
	};
	rank_score + flush_keep + pair_keep + cycle_cnt
}

impl PlayCand {
	/// Evaluates the exact `$J_{\text{combat}}$` score for choosing this play as a
	/// clearing/final action or general tactical candidate.
	#[must_use]
	pub fn combat_utility(&self, w: &CombatEconWeights, hands_left_now: f64, need: f64) -> f64 {
		let p_surv = self.p_clear.clamp(0.0, 1.0);
		let is_lethal = need > 0.0 && self.min_score >= need;
		// Unused hands earn $1 each at end of round.
		let saved_hands_econ = if is_lethal {
			(hands_left_now - 1.0).max(0.0) * w.w_dollar
		} else {
			0.0
		};
		let econ = self.econ_delta + if is_lethal { self.end_round_econ } else { 0.0 };
		let extras = econ * w.w_dollar
			+ self.held_value * w.w_blue_seal
			+ self.scale_delta * w.w_scale_tick
			- num::float(self.glass_count) * w.w_glass_break
			- if self.resets_bus { w.w_scale_tick * 4.0 } else { 0.0 }
			- if self.resets_obelisk {
				w.w_scale_tick * 6.0
			} else {
				0.0
			}
			+ saved_hands_econ;

		if is_lethal {
			w.v0_clear + extras
		} else {
			let prog = if need > 0.0 {
				(self.mean_score / need).clamp(0.0, 1.0)
			} else {
				1.0
			};
			p_surv * (w.v0_clear + extras) + (1.0 - p_surv) * (0.15 * w.v0_clear * prog + 0.15 * extras)
		}
	}
}

/// Checks whether joker `j` is non-scoring utility/econ (copiers should never
/// remain stuck pointing at it during Play).
#[must_use]
pub fn is_non_scoring_utility(j: Joker) -> bool {
	matches!(
		j,
		Joker::Burglar
			| Joker::Cartomancer
			| Joker::Marble
			| Joker::Mail
			| Joker::Burnt
			| Joker::Perkeo
			| Joker::Chicot
			| Joker::Chaos
			| Joker::Cloud9
			| Joker::Rocket
			| Joker::Golden
			| Joker::ToTheMoon
			| Joker::Egg
			| Joker::Gift
			| Joker::Luchador
			| Joker::DietCola
			| Joker::Invisible
			| Joker::RingMaster
			| Joker::Shortcut
			| Joker::FourFingers
			| Joker::Smeared
			| Joker::Pareidolia
			| Joker::Splash
			| Joker::Oops
			| Joker::SixthSense
			| Joker::Trading
			| Joker::Dna
			| Joker::RiffRaff
			| Joker::Certificate
	)
}

/// Resolves which concrete joker index `start` copies after following any
/// `Blueprint` / `Brainstorm` chain (`None` on cycle, out-of-bounds, or debuff).
#[must_use]
pub fn resolve_copy_target(g: &Game, start: usize) -> Option<usize> {
	let nj = g.areas.jokers.len();
	let mut cur = start;
	let mut seen = 0u32;
	while cur < nj && (seen & (1u32 << cur)) == 0 {
		seen |= 1u32 << cur;
		let c = &g.areas.jokers[cur];
		if c.core.debuff {
			return None;
		}
		match c.joker()? {
			Joker::Blueprint => {
				cur += 1;
			}
			Joker::Brainstorm => {
				cur = 0;
			}
			_ => return Some(cur),
		}
	}
	None
}

/// Builds valid `ACT_REORDER_JOKERS` pick array placing copiers on `tgt_slot`
/// while preserving other jokers' relative order (returns `None` if already there
/// or impossible cleanly).
#[must_use]
pub fn make_copy_order(
	nj: usize, blueprints: &[usize], brainstorms: &[usize], tgt_slot: usize,
) -> Option<[i32; MAX_PICKS]> {
	let k = nj.min(MAX_PICKS);
	if k < 2 || tgt_slot >= nj {
		return None;
	}
	let mut order: Vec<usize> = Vec::with_capacity(nj);
	if brainstorms.is_empty() && !blueprints.is_empty() {
		for idx in 0..nj {
			if idx == tgt_slot || blueprints.contains(&idx) {
				continue;
			}
			order.push(idx);
		}
		let t_pos = order.iter().filter(|&&idx| idx < tgt_slot).count();
		let mut with_copiers = Vec::with_capacity(nj);
		with_copiers.extend_from_slice(&order[..t_pos]);
		with_copiers.extend_from_slice(blueprints);
		with_copiers.push(tgt_slot);
		with_copiers.extend_from_slice(&order[t_pos..]);
		if with_copiers[..k].contains(&tgt_slot)
			&& blueprints.iter().all(|b| with_copiers[..k].contains(b))
		{
			order = with_copiers;
		} else {
			let mut front: Vec<usize> = blueprints.iter().copied().take(k - 1).collect();
			front.push(tgt_slot);
			for idx in with_copiers {
				if front.len() >= nj {
					break;
				}
				if !front.contains(&idx) {
					front.push(idx);
				}
			}
			order = front;
		}
	} else {
		let mut front: Vec<usize> = Vec::with_capacity(nj);
		for &bp in blueprints.iter().take(k.saturating_sub(1)) {
			if bp != tgt_slot && !front.contains(&bp) {
				front.push(bp);
			}
		}
		if !front.contains(&tgt_slot) {
			if front.len() >= k {
				return None;
			}
			front.push(tgt_slot);
		}
		for idx in 0..nj {
			if front.len() >= nj {
				break;
			}
			if !front.contains(&idx) {
				front.push(idx);
			}
		}
		order = front;
	}
	let prefix = &order[..k];
	if prefix.iter().enumerate().all(|(pos, &v)| pos == v) {
		return None;
	}
	let mut picks = [-1i32; MAX_PICKS];
	for (pos, &val) in prefix.iter().enumerate() {
		picks[pos] = num::id(val);
	}
	Some(picks)
}

/// Phase-aligned copier swaps before `ACT_SELECT_BLIND`, `ACT_END_SHOP`, or `ACT_DISCARD`.
#[must_use]
pub fn phase_utility_swap_picks(
	g: &Game, hide_face_down: bool, jokers_reordered: bool, mask_reorder_allowed: bool,
	action: i32, discard_mask: Option<CardMask>,
) -> Option<[i32; MAX_PICKS]> {
	if jokers_reordered || !mask_reorder_allowed {
		return None;
	}
	let nj = g.areas.jokers.len();
	if nj < 2 {
		return None;
	}
	if hide_face_down && g.areas.jokers.iter().any(|j| j.core.face_down) {
		return None;
	}

	let mut blueprints = Vec::new();
	let mut brainstorms = Vec::new();
	for (i, j) in g.areas.jokers.iter().enumerate() {
		if j.core.debuff {
			continue;
		}
		match j.joker() {
			Some(Joker::Blueprint) => blueprints.push(i),
			Some(Joker::Brainstorm) => brainstorms.push(i),
			_ => {}
		}
	}
	let copiers: Vec<usize> = blueprints.iter().chain(&brainstorms).copied().collect();
	if copiers.is_empty() {
		return None;
	}

	let act_u = usize::try_from(action).ok()?;
	let all_point_to = |targets: &[usize]| -> bool {
		copiers.iter().all(|&ci| {
			resolve_copy_target(g, ci).is_some_and(|t| targets.contains(&t))
		})
	};

	let tgt_slot = match act_u {
		ACT_SELECT_BLIND => {
			// Guard against leaving a copier directly right of an active Ceremonial Dagger.
			let ceremonial_victims: Vec<usize> = g
				.areas
				.jokers
				.iter()
				.enumerate()
				.filter(|&(_, jc)| !jc.core.debuff && jc.is_joker(Joker::Ceremonial))
				.map(|(idx, _)| idx + 1)
				.collect();
			let cons_room = g.areas.consumables.len()
				< num::trunc(g.areas.limits.consumables.limit).max(1);
			let joker_room = num::float(g.areas.jokers.len()) < g.areas.limits.jokers.limit;
			let wants_marble = g.areas.jokers.iter().any(|jc| {
				!jc.core.debuff
					&& matches!(
						jc.joker(),
						Some(Joker::Hologram | Joker::Stone | Joker::DriversLicense)
					)
			});

			let mut prio = vec![Joker::Burglar];
			if cons_room {
				prio.push(Joker::Cartomancer);
			}
			if joker_room {
				prio.push(Joker::RiffRaff);
			}
			if wants_marble {
				prio.push(Joker::Marble);
			}

			let mut chosen = None;
			for want in prio {
				let slots: Vec<usize> = g
					.areas
					.jokers
					.iter()
					.enumerate()
					.filter(|&(_, jc)| !jc.core.debuff && jc.is_joker(want))
					.map(|(i, _)| i)
					.collect();
				if !slots.is_empty() {
					if !all_point_to(&slots)
						|| copiers.iter().any(|c| ceremonial_victims.contains(c))
					{
						chosen = Some(slots[0]);
					}
					break;
				}
			}
			if let Some(t) = chosen
				&& let Some(picks) = make_copy_order(nj, &blueprints, &brainstorms, t)
			{
				if !picks_puts_copier_after_dagger(g, &picks, &blueprints, &brainstorms) {
					return Some(picks);
				}
				// Try moving copiers + target before Ceremonial Dagger safely.
				let k = nj.min(MAX_PICKS);
				let mut safe_front: Vec<usize> = blueprints
					.iter()
					.chain(&brainstorms)
					.copied()
					.take(k.saturating_sub(1))
					.collect();
				if !safe_front.contains(&t) {
					safe_front.push(t);
				}
				for idx in 0..nj {
					if safe_front.len() >= k {
						break;
					}
					let is_dagger = !g.areas.jokers[idx].core.debuff
						&& g.areas.jokers[idx].is_joker(Joker::Ceremonial);
					if !is_dagger && !safe_front.contains(&idx) {
						safe_front.push(idx);
					}
				}
				for idx in 0..nj {
					if safe_front.len() >= k {
						break;
					}
					if !safe_front.contains(&idx) {
						safe_front.push(idx);
					}
				}
				if safe_front.len() == k && !safe_front.iter().enumerate().all(|(p, &v)| p == v) {
					let mut safe_picks = [-1i32; MAX_PICKS];
					for (p, &v) in safe_front.iter().enumerate() {
						safe_picks[p] = num::id(v);
					}
					if !picks_puts_copier_after_dagger(g, &safe_picks, &blueprints, &brainstorms) {
						return Some(safe_picks);
					}
				}
			}
			return None;
		}
		ACT_END_SHOP => {
			if g.areas.consumables.is_empty() {
				return None;
			}
			let slots: Vec<usize> = g
				.areas
				.jokers
				.iter()
				.enumerate()
				.filter(|&(_, jc)| !jc.core.debuff && jc.is_joker(Joker::Perkeo))
				.map(|(i, _)| i)
				.collect();
			if !slots.is_empty() && !all_point_to(&slots) {
				slots.first().copied()
			} else {
				None
			}
		}
		ACT_DISCARD => {
			let dm = discard_mask?;
			let mail_slots: Vec<usize> = g
				.areas
				.jokers
				.iter()
				.enumerate()
				.filter(|&(_, jc)| !jc.core.debuff && jc.is_joker(Joker::Mail))
				.map(|(i, _)| i)
				.collect();
			let mail_hit = !mail_slots.is_empty()
				&& dm.indices().any(|hi| {
					let c = &g.areas.hand.cards[hi];
					!(hide_face_down && c.core.face_down)
						&& !c.core.debuff
						&& c.effective_rank() == Some(g.round.mail_rank.rank)
				});
			if mail_hit {
				if !all_point_to(&mail_slots) {
					mail_slots.first().copied()
				} else {
					None
				}
			} else {
				let burnt_slots: Vec<usize> = g
					.areas
					.jokers
					.iter()
					.enumerate()
					.filter(|&(_, jc)| !jc.core.debuff && jc.is_joker(Joker::Burnt))
					.map(|(i, _)| i)
					.collect();
				if !burnt_slots.is_empty() && g.round.discards_used <= 0.5 {
					if !all_point_to(&burnt_slots) {
						burnt_slots.first().copied()
					} else {
						None
					}
				} else {
					let faceless_slots: Vec<usize> = g
						.areas
						.jokers
						.iter()
						.enumerate()
						.filter(|&(_, jc)| !jc.core.debuff && jc.is_joker(Joker::Faceless))
						.map(|(i, _)| i)
						.collect();
					let par = g.areas.pareidolia();
					let n_faces = dm
						.indices()
						.filter(|&hi| {
							let c = &g.areas.hand.cards[hi];
							!(hide_face_down && c.core.face_down) && c.is_face(par)
						})
						.count();
					if n_faces >= 3 && !faceless_slots.is_empty() && !all_point_to(&faceless_slots) {
						faceless_slots.first().copied()
					} else {
						None
					}
				}
			}
		}
		_ => None,
	};

	tgt_slot.and_then(|t| make_copy_order(nj, &blueprints, &brainstorms, t))
}

fn picks_puts_copier_after_dagger(
	g: &Game, picks: &[i32; MAX_PICKS], blueprints: &[usize], brainstorms: &[usize],
) -> bool {
	let nj = g.areas.jokers.len();
	let mut perm = Vec::with_capacity(nj);
	for &p in picks {
		if let Ok(u) = usize::try_from(p) {
			perm.push(u);
		}
	}
	for i in 0..nj {
		if !perm.contains(&i) {
			perm.push(i);
		}
	}
	for pos in 0..nj.saturating_sub(1) {
		let left = &g.areas.jokers[perm[pos]];
		let right_idx = perm[pos + 1];
		let right = &g.areas.jokers[right_idx];
		if !left.core.debuff
			&& left.is_joker(Joker::Ceremonial)
			&& !right.ab.eternal()
			&& (blueprints.contains(&right_idx) || brainstorms.contains(&right_idx))
		{
			return true;
		}
	}
	false
}

/// Applies explicit hand card ordering `[ordered]` (matching `BalEnv::hs_order_play`)
/// inside a scratch `Game` before `preview_play` runs.
pub fn apply_play_order_in_scratch(copy: &mut Game, ordered: &[usize]) -> CardMask {
	let ids: Vec<u32> = ordered
		.iter()
		.map(|&i| copy.areas.hand.cards[i].core.id)
		.collect();
	for j in 1..ids.len() {
		let p = copy
			.areas
			.hand
			.cards
			.iter()
			.position(|c| c.core.id == ids[j])
			.expect("card in hand");
		let q = copy
			.areas
			.hand
			.cards
			.iter()
			.position(|c| c.core.id == ids[j - 1])
			.expect("card in hand");
		if p < q {
			let card = copy.areas.hand.cards.remove(p);
			copy.areas.hand.cards.insert(q, card);
		}
	}
	let mut mask = CardMask::EMPTY;
	for id in ids {
		if let Some(pos) = copy.areas.hand.cards.iter().position(|c| c.core.id == id) {
			mask.insert(pos);
		}
	}
	mask
}

/// Applies explicit `ACT_REORDER_JOKERS` prefix `picks` in a scratch `Game`
/// (matching `BalEnv::reorder_jokers` bit-for-bit).
pub fn apply_joker_picks_in_scratch(copy: &mut Game, picks: &[i32; MAX_PICKS]) {
	let nj = copy.areas.jokers.len();
	let mut target_ids: Vec<u32> = Vec::with_capacity(nj);
	let mut used = vec![false; nj];
	for &p in picks {
		if let Ok(idx) = usize::try_from(p)
			&& idx < nj
			&& !used[idx]
		{
			target_ids.push(copy.areas.jokers[idx].core.id);
			used[idx] = true;
		}
	}
	for (i, &u) in used.iter().enumerate() {
		if !u {
			target_ids.push(copy.areas.jokers[i].core.id);
		}
	}
	for (k, &tid) in target_ids.iter().enumerate() {
		if copy.areas.jokers[k].core.id == tid {
			continue;
		}
		if let Some(offset) = copy.areas.jokers[k + 1..]
			.iter()
			.position(|c| c.core.id == tid)
		{
			let card = copy.areas.jokers.remove(k + 1 + offset);
			copy.areas.jokers.insert(k, card);
		}
	}
}

/// Returns candidate play orderings for `mask` (always putting forced cards first
/// to respect `BalEnv::step_select` invariants, then optimizing leftmost card for
/// Hanging Chad / Photograph and +Mult-before-xMult order among scoring cards).
pub(crate) fn candidate_card_orders(
	g: &Game, senv: &ScoreEnv, mask: CardMask, hide_face_down: bool,
) -> Vec<Vec<usize>> {
	let base: Vec<usize> = mask.indices().collect();
	if base.len() <= 1 || (hide_face_down && base.iter().any(|&i| g.areas.hand.cards[i].core.face_down))
	{
		return vec![base];
	}
	let forced: Vec<usize> = base
		.iter()
		.copied()
		.filter(|&i| g.areas.hand.cards[i].forced.is_locked())
		.collect();
	let mut free: Vec<usize> = base
		.iter()
		.copied()
		.filter(|&i| !g.areas.hand.cards[i].forced.is_locked())
		.collect();
	if free.len() <= 1 {
		return vec![base];
	}

	let has_order_joker = !senv.has_hidden_joker
		&& g.areas.jokers.iter().any(|j| {
			!j.core.debuff
				&& matches!(
					j.joker(),
					Some(Joker::HangingChad | Joker::Photograph)
				)
		});
	let has_play_xmult = free.iter().any(|&i| {
		let c = &g.areas.hand.cards[i];
		!c.core.debuff
			&& (c.enhancement == Enhancement::Glass
				|| c.core.edition == Some(Edition::Polychrome))
	});
	if !has_order_joker && !has_play_xmult {
		return vec![base];
	}

	let mut out = vec![base];

	// Order 1: Move highest-impact non-forced card first (Glass / Red Seal / Poly / Face) for HangingChad & Photo,
	// with remaining cards ordered +Chips/+Mult -> Polychrome/Glass.
	let card_first_prio = |idx: usize| -> i32 {
		let c = &g.areas.hand.cards[idx];
		if c.core.debuff {
			return -10;
		}
		let mut p = i32::from(c.rank.id());
		if c.is_face(senv.has_pareidolia) {
			p += 25;
		}
		if c.enhancement == Enhancement::Glass {
			p += 60;
		} else if c.enhancement == Enhancement::Lucky || c.enhancement == Enhancement::Mult {
			p += 20;
		}
		if c.core.edition == Some(Edition::Polychrome) {
			p += 45;
		} else if matches!(c.core.edition, Some(Edition::Holo | Edition::Foil)) {
			p += 15;
		}
		if c.seal == Some(Seal::Red) {
			p += 35;
		}
		p
	};

	free.sort_by(|&a, &b| card_first_prio(b).cmp(&card_first_prio(a)).then(a.cmp(&b)));
	let best_first = free[0];
	let mut opt1 = forced.clone();
	opt1.push(best_first);
	let mut tail: Vec<usize> = free[1..].to_vec();
	// In tail, prefer +Mult (Mult/Holo) BEFORE multiplicative (Glass/Polychrome).
	tail.sort_by_key(|&idx| {
		let c = &g.areas.hand.cards[idx];
		let is_x = !c.core.debuff
			&& (c.enhancement == Enhancement::Glass
				|| c.core.edition == Some(Edition::Polychrome));
		(u8::from(is_x), idx)
	});
	opt1.extend(tail);
	if !out.contains(&opt1) {
		out.push(opt1);
	}

	// Order 2: Ascending except +Mult/Foil before Glass/Polychrome (when Hanging Chad isn't overriding first).
	if has_play_xmult {
		let mut opt2 = forced;
		let mut rest_sorted = free;
		rest_sorted.sort_by_key(|&idx| {
			let c = &g.areas.hand.cards[idx];
			let is_x = !c.core.debuff
				&& (c.enhancement == Enhancement::Glass
					|| c.core.edition == Some(Edition::Polychrome));
			(u8::from(is_x), idx)
		});
		opt2.extend(rest_sorted);
		if !out.contains(&opt2) {
			out.push(opt2);
		}
	}

	out
}

/// Generates & verifies the shortlist of top diverse [`PlayCand`]s via `preview_play`.
#[must_use]
pub fn evaluate_plays(
	g: &Game, senv: &ScoreEnv, w: &CombatEconWeights, hide_face_down: bool,
) -> Vec<PlayCand> {
	let nh = g.areas.hand.cards.len().min(MAX_HAND);
	if nh == 0 {
		return Vec::new();
	}
	let core = core_ctx(g, hide_face_down);
	let mut legal = Vec::new();
	g.legal_actions(&mut legal);
	let need = (g.blind.chips - g.round.chips).max(0.0);

	// Fast evaluate every legal play (for nh <= 9 this covers all <= 381 subsets directly).
	let mut hand_refs: Vec<&PlayingCard> = g.areas.hand.cards.iter().take(nh).collect();
	let mut played_buf: Vec<&PlayingCard> = Vec::with_capacity(MAX_EVAL_CARDS);
	let mut held_buf: Vec<&PlayingCard> = Vec::with_capacity(nh);
	let _ = &mut hand_refs;

	struct PreScored {
		mask: CardMask,
		ht: HandType,
		core_mask: CardMask,
		fast_u: f64,
		fast_score: f64,
		held_val: f64,
		is_sq: bool,
		is_bb_clean: bool,
		is_dna_sixth: bool,
	}

	let has_square = !senv.has_hidden_joker
		&& g.areas
			.jokers
			.iter()
			.any(|j| !j.core.debuff && j.is_joker(Joker::Square));
	let has_blackboard = !senv.has_hidden_joker
		&& g.areas
			.jokers
			.iter()
			.any(|j| !j.core.debuff && j.is_joker(Joker::Blackboard));
	let has_dna = !senv.has_hidden_joker
		&& g.round.hands_played < 0.5
		&& g.areas
			.jokers
			.iter()
			.any(|j| !j.core.debuff && j.is_joker(Joker::Dna));
	let has_sixth = !senv.has_hidden_joker
		&& g.round.hands_played < 0.5
		&& senv.cons_room
		&& g.areas
			.jokers
			.iter()
			.any(|j| !j.core.debuff && j.is_joker(Joker::SixthSense));

	let mut by_type: [Vec<PreScored>; N_HANDS] = from_fn(|_| Vec::new());
	let mut all_scored: Vec<PreScored> = Vec::new();

	for &act in &legal {
		let Action::Play(mask) = act else {
			continue;
		};
		if !mask.fits(nh) {
			continue;
		}
		played_buf.clear();
		held_buf.clear();
		for (idx, c) in g.areas.hand.cards.iter().enumerate().take(nh) {
			if mask.contains(idx) {
				played_buf.push(c);
			} else {
				held_buf.push(c);
			}
		}
		let ph = hand_eval::evaluate(&played_buf, senv.eval_flags);
		let Some(top) = ph.top else {
			continue;
		};
		let hti = top.hand as usize;
		if !is_mask_valid_for_play(g, &core, hti, mask) {
			continue;
		}
		let fe = senv.eval_in_game(g, &played_buf, &held_buf, hide_face_down);
		if fe.debuffed_hand {
			continue;
		}
		let mut core_m = CardMask::EMPTY;
		for (p_i, h_i) in mask.indices().enumerate() {
			if ((top.mask >> p_i) & 1) != 0 {
				core_m.insert(h_i);
			}
		}

		let p_est = if need > 0.0 && fe.min_score >= need {
			1.0
		} else if need > 0.0 {
			(fe.expected_score / need).clamp(0.0, 0.99)
		} else {
			1.0
		};
		let ec = fe.econ_delta + if p_est >= 1.0 { fe.end_round_econ } else { 0.0 };
		let bonus_u = fe.held_value * w.w_blue_seal
			+ ec * w.w_dollar
			+ fe.scale_delta * w.w_scale_tick
			- num::float(fe.glass_count) * w.w_glass_break
			- if fe.resets_bus { w.w_scale_tick * 4.0 } else { 0.0 }
			- if fe.resets_obelisk {
				w.w_scale_tick * 6.0
			} else {
				0.0
			};
		let cycle_bonus = if p_est < 1.0 {
			eval_held_keep(g, senv, &held_buf, mask.len(), hide_face_down)
		} else {
			0.0
		};
		let fast_u = if p_est >= 1.0 {
			100.0 + bonus_u - num::float(mask.len()) * 1e-4
		} else {
			p_est * 50.0 + (fe.expected_score + 1.0).ln() * 0.5 + bonus_u + cycle_bonus
		};

		let is_sq = has_square && mask.len() == 4;
		let is_bb_clean = has_blackboard
			&& held_buf
				.iter()
				.all(|c| !(hide_face_down && c.core.face_down) && c.is_black(senv.has_smeared));
		let is_dna_sixth = mask.len() == 1 && (has_dna || has_sixth);

		let item = PreScored {
			mask,
			ht: top.hand,
			core_mask: core_m,
			fast_u,
			fast_score: fe.expected_score,
			held_val: fe.held_value,
			is_sq,
			is_bb_clean,
			is_dna_sixth,
		};
		by_type[hti].push(PreScored {
			mask: item.mask,
			ht: item.ht,
			core_mask: item.core_mask,
			fast_u: item.fast_u,
			fast_score: item.fast_score,
			held_val: item.held_val,
			is_sq: item.is_sq,
			is_bb_clean: item.is_bb_clean,
			is_dna_sixth: item.is_dna_sixth,
		});
		all_scored.push(item);
	}

	if all_scored.is_empty() {
		return Vec::new();
	}

	// Build diverse finalist masks (up to MAX_PREVIEW_FINALISTS = 56).
	let mut finalists: Vec<(HandType, CardMask, bool)> = Vec::with_capacity(MAX_PREVIEW_FINALISTS);
	let mut seen_masks: Vec<CardMask> = Vec::with_capacity(MAX_PREVIEW_FINALISTS);
	let mut push_final = |ht: HandType, mask: CardMask, is_sp: bool| -> bool {
		if !seen_masks.contains(&mask) && finalists.len() < MAX_PREVIEW_FINALISTS {
			seen_masks.push(mask);
			finalists.push((ht, mask, is_sp));
		}
		finalists.len() < MAX_PREVIEW_FINALISTS
	};

	// 1. Ensure DNA target & Sixth Sense solo-6 are ALWAYS evaluated cleanly when Hand 1.
	if has_sixth {
		for idx in 0..nh {
			let c = &g.areas.hand.cards[idx];
			if !(hide_face_down && c.core.face_down)
				&& !c.core.debuff
				&& !c.is_stone()
				&& c.rank == Rank::Six
			{
				let m = CardMask::from_bits(1u32 << idx);
				if legal.contains(&Action::Play(m))
					&& is_mask_valid_for_play(g, &core, HandType::HighCard as usize, m)
				{
					push_final(HandType::HighCard, m, true);
					break;
				}
			}
		}
	}
	if has_dna {
		let mut best_dna: Option<(i32, CardMask)> = None;
		for idx in 0..nh {
			let c = &g.areas.hand.cards[idx];
			if (hide_face_down && c.core.face_down) || c.core.debuff {
				continue;
			}
			let m = CardMask::from_bits(1u32 << idx);
			if !legal.contains(&Action::Play(m))
				|| !is_mask_valid_for_play(g, &core, HandType::HighCard as usize, m)
			{
				continue;
			}
			let mut sc = i32::from(c.rank.id());
			if c.seal == Some(Seal::Red) {
				sc += 18;
			} else if matches!(c.seal, Some(Seal::Blue | Seal::Gold | Seal::Purple)) {
				sc += 8;
			}
			if c.core.edition == Some(Edition::Polychrome) {
				sc += 14;
			} else if matches!(c.core.edition, Some(Edition::Holo | Edition::Foil)) {
				sc += 5;
			}
			if matches!(c.enhancement, Enhancement::Glass | Enhancement::Steel) {
				sc += 10;
			} else if c.enhancement != Enhancement::Base {
				sc += 4;
			}
			if best_dna.is_none_or(|(b, _)| sc > b) {
				best_dna = Some((sc, m));
			}
		}
		if let Some((_, dm)) = best_dna {
			push_final(HandType::HighCard, dm, true);
		}
	}

	// 2. Best per HandType + best unique cores + top held-value protector per HandType.
	for group in &mut by_type {
		if group.is_empty() {
			continue;
		}
		group.sort_by(|a, b| {
			b.fast_u
				.total_cmp(&a.fast_u)
				.then(b.fast_score.total_cmp(&a.fast_score))
		});
		push_final(group[0].ht, group[0].mask, group[0].is_dna_sixth);
		let mut seen_cores = vec![group[0].core_mask];
		let mut added_cores = 0usize;
		for item in &group[1..] {
			if added_cores >= 3 {
				break;
			}
			if !seen_cores.contains(&item.core_mask) {
				seen_cores.push(item.core_mask);
				push_final(item.ht, item.mask, item.is_dna_sixth);
				added_cores += 1;
			}
		}
		// When not yet lethal and hands remain, ensure max-cycle dead-kicker play (e.g. 5-card cycle)
		// enters exact preview alongside the shortest core play.
		if (need <= 0.0 || group[0].fast_score < need) && g.round.hands_left >= 2.0 && !has_square {
			if let Some(best_cycle) = group
				.iter()
				.filter(|item| {
					item.core_mask == group[0].core_mask
						&& item.mask.len() > group[0].mask.len()
						&& item.held_val + 0.05 >= group[0].held_val
						&& !item.is_dna_sixth
				})
				.max_by(|a, b| a.fast_u.total_cmp(&b.fast_u).then(a.mask.len().cmp(&b.mask.len())))
			{
				push_final(best_cycle.ht, best_cycle.mask, best_cycle.is_dna_sixth);
			}
		}
		// Guarantee a Blue-Seal / Gold / Steel-preserving mask enters exact preview even if ranks are lower.
		if let Some(best_hold) = group
			.iter()
			.filter(|item| item.held_val > group[0].held_val + 0.1 && (need <= 0.0 || item.fast_score >= need * 0.85))
			.max_by(|a, b| a.held_val.total_cmp(&b.held_val).then(a.fast_score.total_cmp(&b.fast_score)))
		{
			push_final(best_hold.ht, best_hold.mask, best_hold.is_dna_sixth);
		}
	}

	// 3. Top Square / Blackboard / overall highest fast_u masks.
	all_scored.sort_by(|a, b| b.fast_u.total_cmp(&a.fast_u));
	if has_square {
		for item in all_scored.iter().filter(|x| x.is_sq).take(4) {
			push_final(item.ht, item.mask, item.is_dna_sixth);
		}
	}
	if has_blackboard {
		for item in all_scored.iter().filter(|x| x.is_bb_clean).take(4) {
			push_final(item.ht, item.mask, item.is_dna_sixth);
		}
	}
	for item in &all_scored {
		if !push_final(item.ht, item.mask, item.is_dna_sixth) {
			break;
		}
	}

	// Exact ground-truth simulation via Scenarios::new + preview_in.
	let scenarios = Scenarios::new(g, TACTICAL_SAMPLES);
	let mut scratch = Scratch::default();
	let mut results: Vec<PlayCand> = Vec::with_capacity(finalists.len());

	for (ht, mask, is_sp) in finalists {
		// Optimize card play ordering only via fast candidate orders (<= 3 per mask).
		let orders = candidate_card_orders(g, senv, mask, hide_face_down);
		let mut best_cand: Option<PlayCand> = None;

		for ord in orders {
			let eval_opt = eval_ordered_play_in_scenarios(
				&mut scratch,
				&scenarios,
				g,
				senv,
				ht,
				mask,
				&ord,
				need,
				hide_face_down,
				is_sp,
			);
			if let Some(c) = eval_opt {
				let take = match &best_cand {
					None => true,
					Some(prev) => {
						c.p_clear > prev.p_clear + 1e-9
							|| ((c.p_clear - prev.p_clear).abs() <= 1e-9
								&& c.mean_score > prev.mean_score + 1e-6)
					}
				};
				if take {
					best_cand = Some(c);
				}
			}
		}
		if let Some(c) = best_cand {
			results.push(c);
		}
	}

	results.sort_by(|a, b| compare_play_cands(a, b, w, g.round.hands_left, need));
	results
}

/// Reconstructs `(full_mask, ordered_hand_indices)` from policy unforced `picks`,
/// automatically prepending any Cerulean Bell forced cards just like [`BalEnv::step`].
#[must_use]
pub(crate) fn picks_to_ordered(g: &Game, picks: &[i32; MAX_PICKS]) -> (CardMask, Vec<usize>) {
	let nh = g.areas.hand.cards.len().min(MAX_HAND);
	let mut ordered: Vec<usize> = Vec::with_capacity(MAX_PICKS);
	let mut mask_bits = 0u32;
	for (i, c) in g.areas.hand.cards.iter().enumerate().take(nh) {
		if c.forced.is_locked() {
			ordered.push(i);
			mask_bits |= 1u32 << i;
		}
	}
	for &p in picks {
		if p < 0 {
			break;
		}
		let Ok(idx) = usize::try_from(p) else {
			continue;
		};
		if idx >= nh || ordered.len() >= MAX_PICKS {
			break;
		}
		if (mask_bits & (1u32 << idx)) == 0 {
			mask_bits |= 1u32 << idx;
			ordered.push(idx);
		}
	}
	(CardMask::from_bits(mask_bits), ordered)
}

/// Evaluates an arbitrary policy card pick array (`picks`) under exact game
/// `Scenarios` + `preview_play` (respecting Cerulean Bell forced cards and
/// zero-peeking), returning `(full_mask, min_score, mean_score, p_clear)`.
#[must_use]
pub fn eval_play_picks(
	g: &Game, senv: &ScoreEnv, picks: &[i32; MAX_PICKS], need: f64, hide_face_down: bool,
) -> Option<(CardMask, f64, f64, f64)> {
	let (mask, ordered) = picks_to_ordered(g, picks);
	if ordered.is_empty() {
		return None;
	}
	let scenarios = Scenarios::new(g, TACTICAL_SAMPLES);
	let mut scratch = Scratch::default();
	let cand = eval_ordered_play_in_scenarios(
		&mut scratch,
		&scenarios,
		g,
		senv,
		HandType::HighCard,
		mask,
		&ordered,
		need,
		hide_face_down,
		false,
	)?;
	Some((mask, cand.min_score, cand.mean_score, cand.p_clear))
}

#[expect(clippy::too_many_arguments, reason = "evaluates one ordered play candidate across Scenarios")]
fn eval_ordered_play_in_scenarios(
	scratch: &mut Scratch, scenarios: &Scenarios<'_>, orig_g: &Game, senv: &ScoreEnv,
	ht: HandType, orig_mask: CardMask, ordered: &[usize], need: f64, hide_face_down: bool,
	is_special_hand1: bool,
) -> Option<PlayCand> {
	let view0 = scenarios.view(0);
	let copy0 = scratch.copy(view0, scenarios.alt(0));
	let reordered_mask = apply_play_order_in_scratch(copy0, ordered);
	let p0 = preview_in(copy0, reordered_mask)?;
	let s0 = if p0.score.is_nan() { 0.0 } else { p0.score };
	let chance = p0.chance || scenarios.hidden();

	let mut scores = [s0; TACTICAL_SAMPLES];
	let mut sampled = 1usize;
	if chance {
		for k in 1..TACTICAL_SAMPLES {
			let vk = scenarios.view(k);
			let ck = scratch.copy(vk, scenarios.alt(k));
			let rm = apply_play_order_in_scratch(ck, ordered);
			if let Some(pk) = preview_in(ck, rm) {
				scores[sampled] = if pk.score.is_nan() { 0.0 } else { pk.score };
				sampled += 1;
			}
		}
	}

	let mean_score = scores[..sampled].iter().sum::<f64>() / num::float(sampled);
	let min_score = scores[..sampled].iter().copied().fold(f64::INFINITY, f64::min);
	let max_score = scores[..sampled].iter().copied().fold(f64::NEG_INFINITY, f64::max);
	let score_chance = (max_score - min_score) > 1e-6;
	let p_clear = if need > 0.0 {
		num::float(scores[..sampled].iter().filter(|&&s| s >= need).count()) / num::float(sampled)
	} else {
		1.0
	};

	// Fast attribute extraction (held_value, glass, econ, scale) from original hand layout.
	let nh = orig_g.areas.hand.cards.len().min(MAX_HAND);
	let mut played_refs = Vec::with_capacity(ordered.len());
	let mut held_refs = Vec::with_capacity(nh);
	for &i in ordered {
		played_refs.push(&orig_g.areas.hand.cards[i]);
	}
	for (i, c) in orig_g.areas.hand.cards.iter().enumerate().take(nh) {
		if !orig_mask.contains(i) {
			held_refs.push(c);
		}
	}
	let fe = senv.eval_in_game(orig_g, &played_refs, &held_refs, hide_face_down);

	let held_keep = if p_clear < 1.0 {
		eval_held_keep(orig_g, senv, &held_refs, ordered.len(), hide_face_down)
	} else {
		0.0
	};

	Some(PlayCand {
		mask: orig_mask,
		ordered: ordered.to_vec(),
		hand_type: ht,
		mean_score,
		min_score,
		p_clear,
		chance,
		score_chance,
		econ_delta: fe.econ_delta,
		end_round_econ: fe.end_round_econ,
		held_value: fe.held_value,
		scale_delta: fe.scale_delta,
		glass_count: fe.glass_count,
		resets_bus: fe.resets_bus,
		resets_obelisk: fe.resets_obelisk,
		jokers_order_picks: None,
		is_special_hand1,
		held_keep,
	})
}

fn compare_play_cands(
	a: &PlayCand, b: &PlayCand, w: &CombatEconWeights, hands_left_now: f64, need: f64,
) -> Ordering {
	let a_leth = need > 0.0 && a.min_score >= need;
	let b_leth = need > 0.0 && b.min_score >= need;
	b_leth
		.cmp(&a_leth)
		.then_with(|| {
			let ua = a.combat_utility(w, hands_left_now, need);
			let ub = b.combat_utility(w, hands_left_now, need);
			ub.total_cmp(&ua)
		})
		.then_with(|| b.p_clear.total_cmp(&a.p_clear))
		.then_with(|| b.mean_score.total_cmp(&a.mean_score))
		.then_with(|| b.held_keep.total_cmp(&a.held_keep))
}

/// Searches safe joker reorderings (`ACT_REORDER_JOKERS` prefix) for `play` in
/// `State::SelectingHand` when `!jokers_reordered` and `order_may_matter(g)`.
///
/// Only recommends a move when it turns non-lethal -> lethal, lifts `P(clear)` by
/// `> 0.005`, adds `>= 2%` score on a non-cleared round, restores a copier stuck
/// on a non-scoring utility joker, or copies `DNA` on a Hand 1 solo copy play.
#[must_use]
pub fn best_play_joker_reorder(
	g: &Game, senv: &ScoreEnv, play: &PlayCand, need: f64, hide_face_down: bool,
) -> Option<[i32; MAX_PICKS]> {
	if senv.has_hidden_joker || !order_may_matter(g) {
		return None;
	}
	let nj = g.areas.jokers.len();
	if !(2..=8).contains(&nj) {
		return None;
	}
	let k = nj.min(MAX_PICKS);

	let mut blueprints = Vec::new();
	let mut brainstorms = Vec::new();
	let mut stuck_before = 0usize;
	let mut dna_slots = Vec::new();

	for (i, jc) in g.areas.jokers.iter().enumerate() {
		if jc.core.debuff {
			continue;
		}
		match jc.joker() {
			Some(Joker::Blueprint) => {
				blueprints.push(i);
				if resolve_copy_target(g, i)
					.is_none_or(|t| g.areas.jokers[t].joker().is_some_and(is_non_scoring_utility))
				{
					stuck_before += 1;
				}
			}
			Some(Joker::Brainstorm) => {
				brainstorms.push(i);
				if resolve_copy_target(g, i)
					.is_none_or(|t| g.areas.jokers[t].joker().is_some_and(is_non_scoring_utility))
				{
					stuck_before += 1;
				}
			}
			Some(Joker::Dna) => dna_slots.push(i),
			_ => {}
		}
	}

	// Hand 1 solo play with DNA -> copy DNA!
	if g.round.hands_played < 0.5 && play.mask.len() == 1 && !dna_slots.is_empty() && (!blueprints.is_empty() || !brainstorms.is_empty()) {
		let all_dna = blueprints
			.iter()
			.chain(&brainstorms)
			.all(|&ci| resolve_copy_target(g, ci).is_some_and(|t| dna_slots.contains(&t)));
		if !all_dna {
			if let Some(picks) = make_copy_order(nj, &blueprints, &brainstorms, dna_slots[0]) {
				return Some(picks);
			}
		}
	}

	let mut cand_orders: Vec<[i32; MAX_PICKS]> = Vec::new();
	let mut push_order = |p: [i32; MAX_PICKS], cap: usize| -> bool {
		if !cand_orders.contains(&p) && cand_orders.len() < cap {
			cand_orders.push(p);
		}
		cand_orders.len() < cap
	};

	// Candidate A: heuristic [+Chips/Passive -> +Mult -> Polychrome -> xMult] sort (if nj <= 5 or front movers).
	{
		let mut sorted_idx: Vec<usize> = (0..nj).collect();
		let tier_of = |i: usize| -> u8 {
			let c = &g.areas.jokers[i];
			if c.core.debuff {
				return 0;
			}
			let Some(j) = c.joker() else { return 0 };
			if matches!(j, Joker::Blueprint | Joker::Brainstorm) {
				return 3;
			}
			if is_non_scoring_utility(j) {
				return 0;
			}
			let is_x = c.ab.x_mult > 1.0
				|| c.ab.caino_xmult > 1.0
				|| c.core.edition == Some(Edition::Polychrome)
				|| matches!(
					j,
					Joker::Duo
						| Joker::Trio | Joker::Order
						| Joker::Tribe | Joker::Family
						| Joker::CardSharp
						| Joker::Acrobat
						| Joker::Blackboard
						| Joker::Cavendish
						| Joker::Baseball
						| Joker::FlowerPot
						| Joker::SeeingDouble
						| Joker::DriversLicense
						| Joker::SteelJoker
						| Joker::Obelisk
						| Joker::Throwback
						| Joker::Stencil
						| Joker::LoyaltyCard
				);
			if is_x { 2 } else { 1 }
		};
		sorted_idx.sort_by_key(|&i| (tier_of(i), i));
		let mut picks = [-1i32; MAX_PICKS];
		for (pos, &val) in sorted_idx.iter().take(k).enumerate() {
			picks[pos] = num::id(val);
		}
		if !(0..k).all(|pos| usize::try_from(picks[pos]).ok() == Some(pos)) {
			let _ = push_order(picks, 32);
		}
	}

	// Candidate B: place Blueprint / Brainstorm onto each active non-utility scoring joker / Mime.
	if !blueprints.is_empty() || !brainstorms.is_empty() {
		for (i, jc) in g.areas.jokers.iter().enumerate() {
			if jc.core.debuff {
				continue;
			}
			let Some(j) = jc.joker() else { continue };
			if matches!(j, Joker::Blueprint | Joker::Brainstorm) || is_non_scoring_utility(j) {
				continue;
			}
			if let Some(p) = make_copy_order(nj, &blueprints, &brainstorms, i) {
				let _ = push_order(p, 32);
			}
		}
	}

	// Candidate C: if nj <= MAX_PICKS (5), try swapping single adjacent/xMult inversions.
	'swap_outer: for a in 0..nj {
		for b in (a + 1)..nj {
			let mut v: Vec<usize> = (0..nj).collect();
			v.swap(a, b);
			if !(0..k).all(|pos| v[pos] == pos) {
				let mut p = [-1i32; MAX_PICKS];
				for (pos, &val) in v.iter().take(k).enumerate() {
					p[pos] = num::id(val);
				}
				if !push_order(p, 16) {
					break 'swap_outer;
				}
			}
		}
	}

	if cand_orders.is_empty() {
		return None;
	}

	let n_eval = if play.chance { TACTICAL_SAMPLES } else { 1 };
	let scenarios = Scenarios::new(g, n_eval);
	let mut scratch = Scratch::default();

	let eval_order = |sc_ref: &mut Scratch, order_picks: Option<&[i32; MAX_PICKS]>| -> Option<(f64, f64, f64)> {
		let mut sum = 0.0f64;
		let mut min_s = f64::INFINITY;
		let mut cnt = 0usize;
		let mut cleared = 0usize;
		for s in 0..n_eval {
			let copy = sc_ref.copy(scenarios.view(s), scenarios.alt(s));
			if let Some(pk) = order_picks {
				apply_joker_picks_in_scratch(copy, pk);
			}
			let rm = apply_play_order_in_scratch(copy, &play.ordered);
			let pr = preview_in(copy, rm)?;
			let sc = if pr.score.is_nan() { 0.0 } else { pr.score };
			sum += sc;
			min_s = min_s.min(sc);
			if need > 0.0 && sc >= need {
				cleared += 1;
			}
			cnt += 1;
		}
		if cnt == 0 {
			return None;
		}
		let mean = sum / num::float(cnt);
		let p_cl = if need > 0.0 {
			num::float(cleared) / num::float(cnt)
		} else {
			1.0
		};
		Some((mean, min_s, p_cl))
	};

	// Paired CRN baseline on the exact same scenarios used for candidates so RNG variance never triggers fake swaps.
	let (base_mean, base_min, base_p_cl) =
		eval_order(&mut scratch, None).unwrap_or((play.mean_score, play.min_score, play.p_clear));
	let base_is_lethal = need <= 0.0 || (play.min_score >= need && base_min >= need);

	let has_held_gold_or_blue = !hide_face_down
		&& g.areas.hand.cards.iter().enumerate().any(|(i, c)| {
			!play.mask.contains(i)
				&& !c.core.debuff
				&& (c.enhancement == Enhancement::Gold
					|| c.enhancement == Enhancement::Steel
					|| c.seal == Some(Seal::Blue))
		});
	let has_mime = g
		.areas
		.jokers
		.iter()
		.any(|j| !j.core.debuff && j.is_joker(Joker::Mime));
	let already_copying_mime = (!blueprints.is_empty() || !brainstorms.is_empty())
		&& blueprints
			.iter()
			.chain(&brainstorms)
			.any(|&ci| resolve_copy_target(g, ci).is_some_and(|t| g.areas.jokers[t].is_joker(Joker::Mime)));

	let mut best_picks: Option<([i32; MAX_PICKS], f64, f64, bool)> = None;

	for picks in cand_orders {
		let Some((mean, min_s, p_cl)) = eval_order(&mut scratch, Some(&picks)) else {
			continue;
		};

		let turns_lethal = need > 0.0 && !base_is_lethal && min_s >= need;
		let lifts_p_clear = p_cl > base_p_cl + 0.005 && min_s + 1e-6 >= base_min;
		let significant_nonlethal_gain = !base_is_lethal
			&& min_s + 1e-6 >= base_min
			&& mean >= (base_mean * MIN_SCORE_REORDER_GAIN).max(base_mean + 1.0);

		let (stuck_after, copies_mime_after) = if stuck_before > 0
			|| (!blueprints.is_empty() || !brainstorms.is_empty()) && has_mime && has_held_gold_or_blue
		{
			let tmp = scratch.copy(g, scenarios.alt(0));
			apply_joker_picks_in_scratch(tmp, &picks);
			let mut stuck = 0usize;
			let mut m_copy = false;
			for ci in 0..tmp.areas.jokers.len() {
				if matches!(tmp.areas.jokers[ci].joker(), Some(Joker::Blueprint | Joker::Brainstorm)) {
					match resolve_copy_target(tmp, ci) {
						None => stuck += 1,
						Some(t) => {
							if tmp.areas.jokers[t].joker().is_some_and(is_non_scoring_utility) {
								stuck += 1;
							}
							if tmp.areas.jokers[t].is_joker(Joker::Mime) {
								m_copy = true;
							}
						}
					}
				}
			}
			(stuck, m_copy)
		} else {
			(stuck_before, false)
		};

		let better_for_stuck_restore = stuck_before > 0
			&& stuck_after < stuck_before
			&& min_s + 1e-6 >= if base_is_lethal { need } else { base_min }
			&& mean + 1e-6 >= base_mean;

		let mime_gold_blue_swap = base_is_lethal
			&& has_mime
			&& has_held_gold_or_blue
			&& !already_copying_mime
			&& copies_mime_after
			&& min_s >= need;

		if turns_lethal || lifts_p_clear || significant_nonlethal_gain || better_for_stuck_restore || mime_gold_blue_swap {
			let priority = turns_lethal || mime_gold_blue_swap;
			let rank_tuple = (
				u8::from(priority),
				p_cl,
				mean,
			);
			let replace = match best_picks {
				None => true,
				Some((_, bp, bm, bt)) => {
					rank_tuple > (u8::from(bt), bp, bm)
				}
			};
			if replace {
				best_picks = Some((picks, p_cl, mean, priority));
			}
		}
	}

	best_picks.map(|(p, _, _, _)| p)
}

/// Validates whether `mask` is legal under `core_ctx`, `debuffs_play`, and card limits.
#[must_use]
pub(crate) fn is_mask_valid_for_play(g: &Game, core: &CoreCtx, ht: usize, mask: CardMask) -> bool {
	let count = mask.len();
	let bits = mask.bits();
	if count == 0
		|| count > MAX_PICKS
		|| count < core.lo
		|| count > core.hi
		|| !mask.fits(core.nh)
		|| (bits & core.forced) != core.forced
	{
		return false;
	}
	if debuffs_play(&g.blind, count, HandType::ALL[ht]) {
		return false;
	}
	let rule_hand = if ht < N_HANDS - 1 { ht } else { HS_ANY };
	let mut prefix = core.forced;
	let mut rem = bits & !core.forced;
	let mut npicks = 0usize;
	while rem != 0 {
		let idx = num::index(rem.trailing_zeros());
		let (cm, _) = core_rule(core, rule_hand, prefix);
		if ((cm >> idx) & 1) == 0 {
			return false;
		}
		prefix |= 1u32 << idx;
		rem &= rem - 1;
		npicks += 1;
		if npicks > MAX_PICKS {
			return false;
		}
	}
	let (_, stop) = core_rule(core, rule_hand, prefix);
	stop
}

/// Encodes `(action_id, unforced_picks)` for a play of poker hand `ht` using
/// `ACT_PLAY_HAND + ht` when `core_rule` admits `ordered_all` cleanly, falling
/// back to `ACT_PLAY` when custom kickers / play ordering requires arbitrary pick order.
#[must_use]
pub fn encode_play_action_picks(
	g: &Game, mask_arr: &[u8], ht: HandType, ordered_all: &[usize],
) -> (i32, [i32; MAX_PICKS]) {
	let forced_picks: Vec<usize> = ordered_all
		.iter()
		.copied()
		.filter(|&i| !g.areas.hand.cards[i].forced.is_locked())
		.collect();
	let mut picks = [-1i32; MAX_PICKS];
	for (k, &idx) in forced_picks.iter().take(MAX_PICKS).enumerate() {
		picks[k] = num::id(idx);
	}

	let hti = ht as usize;
	if hti < N_HANDS - 1 {
		let act_spec = ACT_PLAY_HAND + hti;
		if mask_arr.get(act_spec).copied().unwrap_or(0) != 0 {
			let core = core_ctx(g, true);
			let mut prefix = core.forced;
			let mut ok = true;
			for &c in &forced_picks {
				let (cm, _) = core_rule(&core, hti, prefix);
				if ((cm >> c) & 1) == 0 {
					ok = false;
					break;
				}
				prefix |= 1u32 << c;
			}
			if ok && core_rule(&core, hti, prefix).1 {
				return (num::id(act_spec), picks);
			}
		}
	}
	(num::id(ACT_PLAY), picks)
}
