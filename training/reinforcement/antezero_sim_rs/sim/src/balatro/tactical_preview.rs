//! Neuro-symbolic tactical play & joker-order previews (`State::SelectingHand`).
//!
//! Computes exact in-round play evaluations across all 12 `HandType`s plus a
//! fast single-move joker-order oracle in Rust using [`Scenarios`] (visible
//! state only, zero RNG peeking) so the Policy gets exact arithmetic (`chips ×
//! mult × xMult`, lethal flags, econ/held-card trade-offs, and safe reorder
//! hints) at every combat decision.

use std::cmp::Ordering;

use super::MAX_PICKS;
use super::hand_eval::{CoreCtx, HS_ANY, MAX_HAND, core_ctx, core_rule};
use super::order_mask::order_may_matter;
use crate::actions::Action;
use crate::card::{CardMask, Kind};
use crate::data::{Back, BlindKind, Edition, Enhancement, HandType, Joker, Rank, Seal};
use crate::game::{Game, Scratch, State};
use crate::num;
use crate::obs::Scenarios;
use crate::obs::candidates::{Rough, kicker_plays, preview_in, rough_score};

/// Number of Balatro poker hand types (`HandType::ALL`, FlushFive .. HighCard).
pub const N_HAND_TYPES: usize = 12;
/// Features emitted per hand type in `play_preview`.
pub const PLAY_PREVIEW_F: usize = 8;
/// Features emitted per hand type in `play_masks` (`MAX_HAND` card mask bits).
pub const PLAY_MASKS_F: usize = MAX_HAND;
/// Number of floats in `tactical_ctx` (`8` scalars + `MAX_HAND` card mask bits).
pub const TACTICAL_CTX_F: usize = 8 + MAX_HAND;

/// Number of scenarios evaluated when a play or state depends on chance/hidden cards.
const TACTICAL_SAMPLES: usize = 8;
/// Maximum play simulations per step for `nh <= 9` kicker-deduped Tier-0 scan.
const MAX_TIER0_SIM: usize = 48;
/// Fallback maximum play simulations when `nh > 9` (e.g. Serpent/Bean).
const MAX_FALLBACK_SIM: usize = 32;
/// Minimum capped score ratio (each + 1) to report a joker reorder gain.
const MIN_REORDER_GAIN: f64 = 1.01;
/// Maximum jokers for which the exact single-move oracle runs.
const MAX_ORACLE_JOKERS: usize = 8;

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

/// Precomputes per-card held Econ/Planet/xMult weights once per decision.
fn card_held_values(g: &Game, nh: usize) -> [f64; MAX_HAND] {
	let has_joker = |target: Joker| {
		g.areas
			.jokers
			.iter()
			.any(|j| !j.core.debuff && !j.core.face_down && j.kind == Kind::Joker(target))
	};
	let held_mult = if has_joker(Joker::Mime) { 2.0 } else { 1.0 };
	let has_baron = has_joker(Joker::Baron);
	let has_stm = has_joker(Joker::ShootTheMoon);
	let has_parking = has_joker(Joker::ReservedParking);
	let pareidolia = g.areas.pareidolia();
	let p_park = (g.run.probabilities / 2.0).clamp(0.0, 1.0);
	let mut vals = [0.0f64; MAX_HAND];
	for (i, c) in g.areas.hand.cards.iter().enumerate().take(nh) {
		if c.core.face_down || c.core.debuff {
			continue;
		}
		let trig = held_mult + if c.seal == Some(Seal::Red) { 1.0 } else { 0.0 };
		let mut v = 0.0f64;
		if c.enhancement == Enhancement::Gold {
			v += 1.0 * trig;
		}
		if c.seal == Some(Seal::Blue) {
			v += 1.0 * held_mult;
		}
		if c.enhancement == Enhancement::Steel {
			v += 0.5 * trig;
		}
		if !c.is_stone() {
			if has_baron && c.rank == Rank::King {
				v += 0.75 * trig;
			}
			if has_stm && c.rank == Rank::Queen {
				v += 0.35 * trig;
			}
		}
		if has_parking && c.is_face(pareidolia) {
			v += 0.25 * p_park * trig;
		}
		vals[i] = v;
	}
	vals
}

#[inline]
fn held_card_value_from(vals: &[f64; MAX_HAND], nh: usize, played_mask: CardMask) -> f64 {
	let mut score = 0.0f64;
	for (i, &v) in vals.iter().enumerate().take(nh) {
		if !played_mask.contains(i) {
			score += v;
		}
	}
	(score / 5.0).clamp(0.0, 2.0)
}

#[inline]
fn play_scaling_bonus(g: &Game, nh: usize, mask: CardMask, has_wee: bool, has_square: bool) -> i32 {
	let mut bonus = 0i32;
	if has_wee {
		let mut twos = 0i32;
		for i in mask.indices() {
			if i < nh
				&& let Some(c) = g.areas.hand.cards.get(i)
				&& !c.core.face_down
				&& !c.core.debuff
				&& !c.is_stone()
				&& c.rank == Rank::Two
			{
				twos += 1;
			}
		}
		bonus += 2 * twos;
	}
	if has_square && mask.len() == 4 {
		bonus += 1;
	}
	bonus
}

#[cfg(test)]
/// Scores Econ/Planet/xMult value retained in hand outside `played_mask`
/// (`Gold`, `Blue Seal`, `Steel`, `Baron` Kings, `Shoot the Moon` Queens,
/// amplified by `Mime` and `Red Seal` retriggers).
fn held_card_value(g: &Game, nh: usize, played_mask: CardMask) -> f64 {
	let vals = card_held_values(g, nh);
	held_card_value_from(&vals, nh, played_mask)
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

/// Returns `true` when `mask` can be played legally under active Boss Blind
/// rules and `BalEnv::step_select`'s sequential `core_rule` checks for
/// `HandType::ALL[ht]` (using `HS_ANY` / `ACT_PLAY` semantics at `ht == 11`).
fn is_mask_valid_for_verb(g: &Game, core: &CoreCtx, ht: usize, mask: CardMask) -> bool {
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
	if crate::round::debuffs_play(&g.blind, count, HandType::ALL[ht]) {
		return false;
	}
	let rule_hand = if ht < N_HAND_TYPES - 1 { ht } else { HS_ANY };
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

/// Returns solo un-debuffed 6 mask on Hand 1 when Sixth Sense is active and legal for HighCard.
fn sixth_sense_mask(
	g: &Game,
	view: &Game,
	core: &CoreCtx,
	legal: &[Action],
	nh: usize,
) -> Option<CardMask> {
	if g.round.hands_played >= 0.5
		|| !g
			.areas
			.jokers
			.iter()
			.any(|j| !j.core.debuff && !j.core.face_down && j.kind == Kind::Joker(Joker::SixthSense))
	{
		return None;
	}
	let hc_idx = HandType::HighCard as usize;
	for (idx, c) in view.areas.hand.cards.iter().enumerate().take(nh) {
		if !c.core.face_down && !c.core.debuff && !c.is_stone() && c.rank == Rank::Six {
			let six_mask = CardMask::from_bits(1u32 << idx);
			if legal.contains(&Action::Play(six_mask))
				&& is_mask_valid_for_verb(g, core, hc_idx, six_mask)
			{
				return Some(six_mask);
			}
		}
	}
	None
}

/// Returns highest-value visible single-card copy target on Hand 1 when DNA is active.
fn dna_target_mask(
	g: &Game,
	view: &Game,
	core: &CoreCtx,
	legal: &[Action],
	nh: usize,
) -> Option<CardMask> {
	if g.round.hands_played >= 0.5
		|| !g
			.areas
			.jokers
			.iter()
			.any(|j| !j.core.debuff && !j.core.face_down && j.kind == Kind::Joker(Joker::Dna))
	{
		return None;
	}
	let hc_idx = HandType::HighCard as usize;
	let mut best: Option<(i32, CardMask)> = None;
	for (idx, c) in view.areas.hand.cards.iter().enumerate().take(nh) {
		if c.core.face_down || c.core.debuff {
			continue;
		}
		let mask = CardMask::from_bits(1u32 << idx);
		if !legal.contains(&Action::Play(mask)) || !is_mask_valid_for_verb(g, core, hc_idx, mask) {
			continue;
		}
		let mut score: i32 = i32::from(c.rank.id());
		if c.seal == Some(Seal::Red) {
			score += 10;
		} else if matches!(c.seal, Some(Seal::Gold | Seal::Blue | Seal::Purple)) {
			score += 5;
		}
		if c.core.edition == Some(Edition::Polychrome) {
			score += 8;
		} else if matches!(c.core.edition, Some(Edition::Holo | Edition::Foil)) {
			score += 3;
		}
		if matches!(c.enhancement, Enhancement::Glass | Enhancement::Steel) {
			score += 6;
		} else if c.enhancement != Enhancement::Base {
			score += 2;
		}
		if best.is_none_or(|(bs, _)| score > bs) {
			best = Some((score, mask));
		}
	}
	best.map(|(_, m)| m)
}

/// Tier-0 kicker-deduped shortlist: evaluates every distinct `(HandType, scoring_core)`
/// representative when `nh <= 9` (up to `MAX_TIER0_SIM`), conserving held economy/seals
/// while avoiding redundant kicker rollouts. Falls back to `MAX_FALLBACK_SIM` for `nh > 9`.
fn shortlist_per_hand_type(
	g: &Game,
	view: &Game,
	core: &CoreCtx,
	nh: usize,
	scenarios_hidden: bool,
	held_vals: &[f64; MAX_HAND],
) -> (Vec<(usize, CardMask)>, Option<CardMask>) {
	let flags = view.areas.eval_flags();
	let plasma = view.setup.back == Back::Plasma;
	let mut legal = Vec::new();
	g.legal_actions(&mut legal);

	let sim_cap = if nh <= 9 { MAX_TIER0_SIM } else { MAX_FALLBACK_SIM };
	let has_active = |target: Joker| {
		g.areas
			.jokers
			.iter()
			.any(|j| !j.core.debuff && !j.core.face_down && j.kind == Kind::Joker(target))
	};
	let has_square = has_active(Joker::Square);
	let kicker_sensitive = scenarios_hidden
		|| view.blind.kind == Some(BlindKind::Psychic)
		|| has_active(Joker::Blackboard)
		|| has_active(Joker::RaisedFist)
		|| has_active(Joker::Half)
		|| has_square
		|| has_active(Joker::Wee)
		|| has_active(Joker::Blueprint)
		|| has_active(Joker::Brainstorm);

	let mut by_type: [Vec<(Rough, f64)>; N_HAND_TYPES] = std::array::from_fn(|_| Vec::new());
	for &a in &legal {
		let Action::Play(mask) = a else {
			continue;
		};
		if !mask.fits(nh) {
			continue;
		}
		let r = rough_score(&view.areas, &view.blind, &view.hands, mask, flags, plasma);
		if let Some((ht, _)) = r.core {
			let hti = ht as usize;
			if is_mask_valid_for_verb(g, core, hti, mask) {
				let hv = held_card_value_from(held_vals, nh, mask);
				by_type[hti].push((r, hv));
			}
		}
	}

	let mut tier1: Vec<(usize, CardMask)> = Vec::with_capacity(N_HAND_TYPES);
	let mut tier2_scored: Vec<(f64, usize, CardMask)> = Vec::with_capacity(sim_cap);
	let mut top_cores: Vec<CardMask> = Vec::with_capacity(N_HAND_TYPES);
	let mut seen_masks: Vec<CardMask> = Vec::with_capacity(sim_cap);
	let mut sq_candidates: Vec<(usize, CardMask)> = Vec::new();

	for (ht, group) in by_type.iter_mut().enumerate() {
		if group.is_empty() {
			continue;
		}
		// Within the same `(HandType, scoring_core)`, prefer max held-card value and fewest cards.
		group.sort_by(|(a, hva), (b, hvb)| {
			hvb.total_cmp(hva)
				.then(a.mask.len().cmp(&b.mask.len()))
				.then(b.estimate.total_cmp(&a.estimate))
				.then(a.mask.cmp(&b.mask))
		});

		let mut seen_cores: Vec<CardMask> = Vec::new();
		let mut deduped: Vec<(Rough, f64)> = Vec::new();
		for &(r, hv) in group.iter() {
			let (_, c_mask) = r.core.expect("core filtered above");
			if !seen_cores.contains(&c_mask) {
				seen_cores.push(c_mask);
				deduped.push((r, hv));
			}
			if has_square && r.mask.len() == 4 && sq_candidates.len() < 4 && !sq_candidates.iter().any(|&(_, m)| m == r.mask) {
				sq_candidates.push((ht, r.mask));
			}
		}

		// Pick highest-estimate representative as tier1 for this HandType; put remaining cores in tier2.
		deduped.sort_by(|(a, hva), (b, hvb)| {
			b.estimate
				.total_cmp(&a.estimate)
				.then(hvb.total_cmp(hva))
				.then(a.mask.len().cmp(&b.mask.len()))
				.then(a.mask.cmp(&b.mask))
		});
		for (idx, (r, _)) in deduped.into_iter().enumerate() {
			if seen_masks.contains(&r.mask) {
				continue;
			}
			seen_masks.push(r.mask);
			if idx == 0 {
				tier1.push((ht, r.mask));
				top_cores.push(r.mask);
			} else {
				tier2_scored.push((r.estimate, ht, r.mask));
			}
		}
	}

	// Prioritize higher rough-estimate cores in tier2 if sim_cap is ever reached (e.g. Splash, Five-of-a-Kind combos, or nh > 9).
	tier2_scored.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.2.len().cmp(&b.2.len())));
	let mut tier2: Vec<(usize, CardMask)> = tier2_scored.into_iter().map(|(_, ht, m)| (ht, m)).collect();

	// Ensure solo un-debuffed 6 (Sixth Sense) and DNA copy target are always at the front of tier2 on Hand 1.
	let six_mask = sixth_sense_mask(g, view, core, &legal, nh);
	let dna_mask = dna_target_mask(g, view, core, &legal, nh);
	let special_hc_mask = six_mask.or(dna_mask);
	let hc_idx = HandType::HighCard as usize;
	for sp_m in [dna_mask, six_mask].into_iter().flatten() {
		if let Some(pos) = tier1.iter().position(|&(_, m)| m == sp_m) {
			let _ = pos;
			continue;
		}
		tier2.retain(|&(_, m)| m != sp_m);
		seen_masks.push(sp_m);
		tier2.insert(0, (hc_idx, sp_m));
	}

	if kicker_sensitive {
		for km in kicker_plays(&view.areas, &top_cores[..top_cores.len().min(6)], nh) {
			if !seen_masks.contains(&km) && legal.contains(&Action::Play(km)) {
				let r = rough_score(&view.areas, &view.blind, &view.hands, km, flags, plasma);
				if let Some((ht, _)) = r.core {
					let hti = ht as usize;
					if is_mask_valid_for_verb(g, core, hti, km) {
						seen_masks.push(km);
						tier2.insert(0, (hti, km));
					}
				}
			}
		}
		for (hti, sqm) in sq_candidates {
			if !seen_masks.contains(&sqm) {
				seen_masks.push(sqm);
				tier2.insert(0, (hti, sqm));
			}
		}
	}

	let mut out = tier1;
	for item in tier2 {
		if out.len() >= sim_cap {
			break;
		}
		out.push(item);
	}
	out.truncate(sim_cap);
	(out, special_hc_mask)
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

/// Writes `[N_HAND_TYPES * PLAY_PREVIEW_F]` per-hand-type preview features,
/// `[TACTICAL_CTX_F]` global tactical context + best-play card mask bits, and
/// `[N_HAND_TYPES * PLAY_MASKS_F]` per-`HandType` optimal candidate card masks.
///
/// When `hide_face_down` is set and any joker lies face down, emits zeros so
/// previews never leak hidden joker identities (matching `obs::hidden_scoring_state`).
#[cfg(test)]
pub(super) fn write_tactical_preview(
	g: &Game,
	hide_face_down: bool,
	play_out: &mut [f32],
	ctx_out: &mut [f32],
	masks_out: &mut [f32],
) {
	write_tactical_preview_with_core(g, hide_face_down, None, play_out, ctx_out, masks_out);
}

/// Same as [`write_tactical_preview`], optionally reusing a precomputed/filter-intersected
/// [`CoreCtx`] so active `TRIGGER_JOKER_i` play filters restrict `play_preview`, `play_masks`,
/// and `tactical_ctx` strictly to legal filtered plays.
pub(super) fn write_tactical_preview_with_core(
	g: &Game,
	hide_face_down: bool,
	filtered_core: Option<&CoreCtx>,
	play_out: &mut [f32],
	ctx_out: &mut [f32],
	masks_out: &mut [f32],
) {
	play_out[..N_HAND_TYPES * PLAY_PREVIEW_F].fill(0.0);
	ctx_out[..TACTICAL_CTX_F].fill(0.0);
	masks_out[..N_HAND_TYPES * PLAY_MASKS_F].fill(0.0);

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
	let owned_core;
	let core = match filtered_core {
		Some(c) => c,
		None => {
			owned_core = core_ctx(g, hide_face_down);
			&owned_core
		}
	};
	let held_vals = card_held_values(g, nh);
	let (shortlist, special_hc_mask) =
		shortlist_per_hand_type(g, scenarios.view(0), core, nh, scenarios.hidden(), &held_vals);
	if shortlist.is_empty() {
		return;
	}

	let need = nan_to_zero(g.blind.chips - g.round.chips).max(0.0);
	let mut scratch = Scratch::default();
	let hc_ht = HandType::HighCard as usize;
	let has_wee = g
		.areas
		.jokers
		.iter()
		.any(|j| !j.core.debuff && !(hide_face_down && j.core.face_down) && j.is_joker(Joker::Wee));
	let has_square = g
		.areas
		.jokers
		.iter()
		.any(|j| !j.core.debuff && !(hide_face_down && j.core.face_down) && j.is_joker(Joker::Square));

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
			Some((prev_mask, prev_s0, prev_chance)) => {
				let cur_leth = need > 0.0 && !chance && s0 >= need;
				let prev_leth = need > 0.0 && !prev_chance && prev_s0 >= need;
				let sb = play_scaling_bonus(scenarios.view(0), nh, mask, has_wee, has_square);
				let prev_sb = play_scaling_bonus(scenarios.view(0), nh, prev_mask, has_wee, has_square);
				if cur_leth && prev_leth {
					let hv = held_card_value_from(&held_vals, nh, mask);
					let prev_hv = held_card_value_from(&held_vals, nh, prev_mask);
					if (hv - prev_hv).abs() > 1e-9 {
						hv > prev_hv
					} else if sb != prev_sb {
						sb > prev_sb
					} else {
						mask.len() < prev_mask.len() || (mask.len() == prev_mask.len() && s0 > prev_s0)
					}
				} else if ht == hc_ht && !cur_leth && !prev_leth && let Some(sp_m) = special_hc_mask {
					if mask == sp_m {
						true
					} else if prev_mask == sp_m {
						false
					} else {
						s0 > prev_s0
					}
				} else {
					let hv = held_card_value_from(&held_vals, nh, mask);
					let prev_hv = held_card_value_from(&held_vals, nh, prev_mask);
					let close_10 = (s0 - prev_s0).abs() <= 0.10 * s0.max(prev_s0).max(1.0);
					let score_close = (s0 - prev_s0).abs() <= 0.05 * s0.max(prev_s0).max(1.0);
					if close_10 && sb != prev_sb && (hv - prev_hv).abs() <= 1e-9 {
						sb > prev_sb
					} else if close_10 && sb > prev_sb && hv >= prev_hv - 1e-9 {
						true
					} else if close_10 && prev_sb > sb && prev_hv >= hv - 1e-9 {
						false
					} else if score_close && (hv - prev_hv).abs() > 1e-9 {
						hv > prev_hv
					} else {
						s0 > prev_s0
					}
				}
			}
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
		let held_value = held_card_value_from(&held_vals, nh, mask);

		let row = &mut play_out[ht * PLAY_PREVIEW_F..(ht + 1) * PLAY_PREVIEW_F];
		row[0] = 1.0;
		row[1] = num::feat(mean.max(0.0).ln_1p());
		row[2] = num::feat((mean / need.max(1.0)).clamp(0.0, 4.0));
		row[3] = if lethal { 1.0 } else { 0.0 };
		row[4] = num::feat(p_clear.clamp(0.0, 1.0));
		row[5] = 0.0;
		row[6] = num::feat(econ_delta);
		row[7] = num::feat(held_value);

		let mrow = &mut masks_out[ht * PLAY_MASKS_F..(ht + 1) * PLAY_MASKS_F];
		for i in mask.indices() {
			if i < PLAY_MASKS_F {
				mrow[i] = 1.0;
			}
		}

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
	use crate::balatro::{
		ACT_PLAY, ACT_PLAY_HAND, BalConfig, BalEnv, N_ACTIONS, N_SEL_VERBS, OBS_GROUPS, OBS_SIZE,
		SEL_F, write_obs,
	};
	use crate::data::{Back, Joker, Rank, Suit};
	use crate::inject::Inject;
	use crate::Stake;

	fn zero_bufs() -> (Vec<f32>, Vec<f32>, Vec<f32>) {
		(
			vec![0.0; N_HAND_TYPES * PLAY_PREVIEW_F],
			vec![0.0; TACTICAL_CTX_F],
			vec![0.0; N_HAND_TYPES * PLAY_MASKS_F],
		)
	}

	fn play_action_for_ht(ht: usize) -> usize {
		if ht < N_HAND_TYPES - 1 {
			ACT_PLAY_HAND + ht
		} else {
			ACT_PLAY
		}
	}

	#[test]
	fn non_combat_states_emit_exact_zeros() {
		let mut g = Game::new_run("TAC_NONCOMBAT", Back::Red, Stake::White);
		assert_eq!(g.flow.state, State::BlindSelect);
		let (mut pp, mut tc, mut pm) = zero_bufs();
		write_tactical_preview(&g, true, &mut pp, &mut tc, &mut pm);
		assert!(pp.iter().all(|&x| x == 0.0));
		assert!(tc.iter().all(|&x| x == 0.0));
		assert!(pm.iter().all(|&x| x == 0.0));

		// Beat round 1 and enter shop -> still zeros.
		g.step(Action::SelectBlind).unwrap();
		g.blind.chips = 1.0;
		g.step(Action::Play(CardMask::from_bits(1))).unwrap();
		g.step(Action::CashOut).unwrap();
		assert_eq!(g.flow.state, State::Shop);
		pp.fill(9.0);
		tc.fill(9.0);
		pm.fill(9.0);
		write_tactical_preview(&g, true, &mut pp, &mut tc, &mut pm);
		assert!(pp.iter().all(|&x| x == 0.0));
		assert!(tc.iter().all(|&x| x == 0.0));
		assert!(pm.iter().all(|&x| x == 0.0));
	}

	#[test]
	fn detects_guaranteed_lethal_and_card_mask() {
		let mut g = Game::new_run("TAC_LETHAL", Back::Red, Stake::White);
		g.step(Action::SelectBlind).unwrap();
		g.blind.chips = 20.0; // Low blind so a single high card/pair cleanly clears it
		let (mut pp, mut tc, mut pm) = zero_bufs();
		write_tactical_preview(&g, true, &mut pp, &mut tc, &mut pm);

		assert_eq!(tc[0], 1.0, "any_guaranteed_lethal should be 1.0");
		assert!(tc[1] >= 1.0, "best_overall_ratio should be >= 1.0");
		assert!(tc[7] > 0.0, "n_lethal_hand_types fraction should be > 0");
		let mask_bits: usize = tc[8..].iter().filter(|&&v| v == 1.0).count();
		assert!((1..=5).contains(&mask_bits), "best play mask should select 1..5 cards, got {mask_bits}");
		assert!(pp.iter().all(|x| x.is_finite()) && tc.iter().all(|x| x.is_finite()));
		assert!(pm.iter().all(|&x| x == 0.0 || x == 1.0));
	}

	#[test]
	fn non_lethal_reports_zero_lethal_flag() {
		let mut g = Game::new_run("TAC_NONLETHAL", Back::Red, Stake::White);
		g.step(Action::SelectBlind).unwrap();
		g.blind.chips = 1_000_000_000.0;
		let (mut pp, mut tc, mut pm) = zero_bufs();
		write_tactical_preview(&g, true, &mut pp, &mut tc, &mut pm);

		assert_eq!(tc[0], 0.0, "unreachable blind must not report lethal");
		assert_eq!(tc[7], 0.0);
		assert!(tc[2] > 0.0, "best_overall_log must still be positive");
		for ht in 0..N_HAND_TYPES {
			assert_eq!(pp[ht * PLAY_PREVIEW_F + 3], 0.0);
			let row_sum: f32 = pm[ht * PLAY_MASKS_F..(ht + 1) * PLAY_MASKS_F].iter().sum();
			if pp[ht * PLAY_PREVIEW_F] > 0.0 {
				assert!((1.0..=5.0).contains(&row_sum));
			} else {
				assert_eq!(row_sum, 0.0);
			}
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

		let (mut pp, mut tc, mut pm) = zero_bufs();
		write_tactical_preview(&g, true, &mut pp, &mut tc, &mut pm);
		assert!(
			tc[4] > 0.0,
			"Moving Joker (+4 mult) before Cavendish (x3) must report positive reorder_best_gain_log, got {}",
			tc[4]
		);
		let any_row_gain = (0..N_HAND_TYPES).any(|h| pp[h * PLAY_PREVIEW_F + 5] > 0.0);
		assert!(any_row_gain);
		assert!(pm.iter().any(|&v| v == 1.0));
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
		let (mut pp1, mut tc1, mut pm1) = zero_bufs();
		let (mut pp2, mut tc2, mut pm2) = zero_bufs();
		write_tactical_preview(&g, false, &mut pp1, &mut tc1, &mut pm1);
		write_tactical_preview(&g, false, &mut pp2, &mut tc2, &mut pm2);
		assert_eq!(pp1, pp2);
		assert_eq!(tc1, tc2);
		assert_eq!(pm1, pm2);
		assert_eq!(tc1[4], 0.0, "Face-down jokers must not leak reorder oracle");
		assert!(pp1.iter().all(|x| x.is_finite()) && tc1.iter().all(|x| x.is_finite()));

		write_tactical_preview(&g, true, &mut pp1, &mut tc1, &mut pm1);
		assert!(pp1.iter().all(|&x| x == 0.0));
		assert!(tc1.iter().all(|&x| x == 0.0));
		assert!(pm1.iter().all(|&x| x == 0.0));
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
		let core = core_ctx(&g, true);
		let held_vals = card_held_values(&g, nh);
		let (sl, sp_m) = shortlist_per_hand_type(&g, &g, &core, nh, false, &held_vals);
		let has_solo_six = sl.iter().any(|&(_, m)| m == CardMask::from_bits(1u32 << 3));
		assert!(has_solo_six, "Sixth Sense shortlist should include solo 6 on Hand 1");
		assert_eq!(sp_m, Some(CardMask::from_bits(1u32 << 3)));
		let mut play_out = vec![0.0f32; N_HAND_TYPES * PLAY_PREVIEW_F];
		let mut ctx_out = vec![0.0f32; TACTICAL_CTX_F];
		let mut masks_out = vec![0.0f32; N_HAND_TYPES * PLAY_MASKS_F];
		write_tactical_preview(&g, true, &mut play_out, &mut ctx_out, &mut masks_out);
		let hc_row = &masks_out[(HandType::HighCard as usize) * PLAY_MASKS_F..(HandType::HighCard as usize + 1) * PLAY_MASKS_F];
		assert_eq!(hc_row[3], 1.0, "HighCard play_mask must preserve solo 6 for Sixth Sense");
		assert_eq!(hc_row[0], 0.0, "Higher HighCard (Ace) must not overwrite solo 6");
	}

	#[test]
	fn play_masks_match_best_and_respect_boss_blinds() {
		assert_eq!(OBS_SIZE, 9487);
		let masks_end = OBS_GROUPS
			.iter()
			.take_while(|(n, ..)| *n != "shop_cap_ctx")
			.map(|(_, r, c)| r * c)
			.sum::<usize>();
		let masks_off: usize = OBS_GROUPS
			.iter()
			.take_while(|(n, ..)| *n != "play_masks")
			.map(|(_, r, c)| r * c)
			.sum();
		let tac_off: usize = OBS_GROUPS
			.iter()
			.take_while(|(n, ..)| *n != "tactical_ctx")
			.map(|(_, r, c)| r * c)
			.sum();
		assert_eq!(masks_off, 8640);
		assert_eq!(tac_off + TACTICAL_CTX_F, masks_off);

		// 1. Normal combat: every non-zero play_masks row executes legally in BalEnv, and
		//    the overall best HandType row matches tactical_ctx[8..32] identically.
		let mut g = Game::new_run("TAC_PM_EXEC", Back::Red, Stake::White);
		g.step(Action::SelectBlind).unwrap();
		g.areas.hand.cards[0].rank = Rank::Ace;
		g.areas.hand.cards[0].suit = Suit::Spades;
		g.areas.hand.cards[1].rank = Rank::Ace;
		g.areas.hand.cards[1].suit = Suit::Hearts;
		g.areas.hand.cards[2].rank = Rank::King;
		g.areas.hand.cards[2].suit = Suit::Spades;
		g.areas.hand.cards[3].rank = Rank::Queen;
		g.areas.hand.cards[3].suit = Suit::Spades;
		g.areas.hand.cards[4].rank = Rank::Jack;
		g.areas.hand.cards[4].suit = Suit::Spades;
		g.areas.hand.cards[5].rank = Rank::Ten;
		g.areas.hand.cards[5].suit = Suit::Spades;

		let mut obs = vec![0.0f32; OBS_SIZE];
		write_obs(&mut g, true, None, false, &mut obs);
		let tc = &obs[tac_off..masks_off];
		let pm = &obs[masks_off..masks_end];
		let best_ht_feat = tc[6];
		let best_ht = ((best_ht_feat * N_HAND_TYPES as f32).round() as usize).saturating_sub(1);
		assert_eq!(
			&pm[best_ht * PLAY_MASKS_F..(best_ht + 1) * PLAY_MASKS_F],
			&tc[8..32],
			"play_masks[best_ht] must match tactical_ctx[8..32]"
		);

		let cfg = BalConfig::default();
		for ht in 0..N_HAND_TYPES {
			let row = &pm[ht * PLAY_MASKS_F..(ht + 1) * PLAY_MASKS_F];
			let cards: Vec<i32> = row
				.iter()
				.enumerate()
				.filter(|&(_, &v)| v > 0.5)
				.map(|(i, _)| i as i32)
				.collect();
			if cards.is_empty() {
				continue;
			}
			let mut env = BalEnv::new(cfg.clone());
			env.load_game(g.clone(), false);
			let act = play_action_for_ht(ht) as i32;
			let info = env.step_select(act, &cards);
			assert_eq!(info.illegal, 0, "play_masks[{ht}] ({cards:?}) must execute legally");
		}

		// 2. The Psychic: every non-zero mask must select exactly 5 cards.
		let mut gp = g.clone();
		gp.blind.kind = Some(BlindKind::Psychic);
		gp.blind.disabled = false;
		write_obs(&mut gp, true, None, false, &mut obs);
		let pm_p = &obs[masks_off..masks_end];
		assert!(pm_p.iter().any(|&v| v > 0.5));
		for ht in 0..N_HAND_TYPES {
			let row = &pm_p[ht * PLAY_MASKS_F..(ht + 1) * PLAY_MASKS_F];
			let cards: Vec<i32> = row
				.iter()
				.enumerate()
				.filter(|&(_, &v)| v > 0.5)
				.map(|(i, _)| i as i32)
				.collect();
			if cards.is_empty() {
				continue;
			}
			assert_eq!(cards.len(), 5, "Psychic play_masks[{ht}] must have 5 cards");
			let mut env = BalEnv::new(cfg.clone());
			env.load_game(gp.clone(), false);
			let info = env.step_select(play_action_for_ht(ht) as i32, &cards);
			assert_eq!(info.illegal, 0);
		}

		// 3. Cerulean Bell: forced card must appear in every non-zero mask and stripping
		//    forced cards yields legal BalEnv::step_select execution.
		let mut gc = g.clone();
		gc.blind.kind = Some(BlindKind::FinalBell);
		gc.blind.disabled = false;
		gc.areas.hand.cards[6].forced = crate::card::Forced::Locked { place: 0 };
		let mut env_c = BalEnv::new(cfg.clone());
		env_c.load_game(gc.clone(), false);
		let mut sel = vec![0.0f32; SEL_F];
		let mut m = vec![0u8; N_ACTIONS];
		let mut sp = vec![0i32; N_SEL_VERBS * 3];
		let mut hc = vec![0i32; super::super::HS_CTX];
		env_c.write_all_obs(&mut obs, &mut sel, &mut m, &mut sp, &mut hc);
		let pm_c = &obs[masks_off..masks_end];
		assert!(pm_c.iter().any(|&v| v > 0.5));
		for ht in 0..N_HAND_TYPES {
			let row = &pm_c[ht * PLAY_MASKS_F..(ht + 1) * PLAY_MASKS_F];
			if row.iter().all(|&v| v < 0.5) {
				continue;
			}
			assert!(row[6] > 0.5, "Cerulean Bell forced card 6 must be in play_masks[{ht}]");
			let non_forced: Vec<i32> = row
				.iter()
				.enumerate()
				.filter(|&(i, &v)| i != 6 && v > 0.5)
				.map(|(i, _)| i as i32)
				.collect();
			let mut env_step = env_c.clone();
			let info = env_step.step_select(play_action_for_ht(ht) as i32, &non_forced);
			assert_eq!(info.illegal, 0, "Cerulean Bell stripped picks must be legal for ht={ht}");
		}

		// 4. The Eye / The Mouth: debuffed hand types must emit all zeros.
		let mut ge = g.clone();
		ge.blind.kind = Some(BlindKind::Eye);
		ge.blind.disabled = false;
		ge.blind.eye_hands.insert(HandType::Pair);
		ge.blind.eye_hands.insert(HandType::Flush);
		write_obs(&mut ge, true, None, false, &mut obs);
		let pm_e = &obs[masks_off..masks_end];
		let pair_idx = HandType::Pair as usize;
		let flush_idx = HandType::Flush as usize;
		assert!(pm_e[pair_idx * PLAY_MASKS_F..(pair_idx + 1) * PLAY_MASKS_F].iter().all(|&v| v == 0.0));
		assert!(pm_e[flush_idx * PLAY_MASKS_F..(flush_idx + 1) * PLAY_MASKS_F].iter().all(|&v| v == 0.0));

		let mut gm = g.clone();
		gm.blind.kind = Some(BlindKind::Mouth);
		gm.blind.disabled = false;
		gm.blind.only_hand = Some(HandType::Flush);
		write_obs(&mut gm, true, None, false, &mut obs);
		let pm_m = &obs[masks_off..masks_end];
		for ht in 0..N_HAND_TYPES {
			if ht != flush_idx {
				assert!(
					pm_m[ht * PLAY_MASKS_F..(ht + 1) * PLAY_MASKS_F].iter().all(|&v| v == 0.0),
					"The Mouth (only Flush) must zero play_masks[{ht}]"
				);
			}
		}

		// 5. Face-down card with obs_hide_face_down=true: any emitted mask must be legal
		//    in BalEnv::step_select even though face-down card has hidden rank/suit.
		let mut gf = g.clone();
		gf.areas.hand.cards[1].core.face_down = true;
		let mut env_f = BalEnv::new(cfg);
		env_f.load_game(gf, false);
		env_f.write_all_obs(&mut obs, &mut sel, &mut m, &mut sp, &mut hc);
		let pm_f = &obs[masks_off..masks_end];
		for ht in 0..N_HAND_TYPES {
			let row = &pm_f[ht * PLAY_MASKS_F..(ht + 1) * PLAY_MASKS_F];
			let cards: Vec<i32> = row
				.iter()
				.enumerate()
				.filter(|&(_, &v)| v > 0.5)
				.map(|(i, _)| i as i32)
				.collect();
			if cards.is_empty() {
				continue;
			}
			let mut env_step = env_f.clone();
			let info = env_step.step_select(play_action_for_ht(ht) as i32, &cards);
			assert_eq!(info.illegal, 0, "Face-down play_masks[{ht}] ({cards:?}) must not be illegal");
		}
	}

	#[test]
	fn tier0_dedup_finds_low_rank_glass_lethal_and_conserves_blue_seal() {
		// Case 1: HighCard of a Polychrome Glass Two outscores Ace/King/Queen under Photograph/Glass
		// even though its joker-free rough_score ranks dead last among 8 singletons.
		let mut g = Game::new_run("TAC_TIER0_GLASS", Back::Red, Stake::White);
		g.step(Action::SelectBlind).unwrap();
		let ranks = [
			Rank::Ace,
			Rank::King,
			Rank::Queen,
			Rank::Jack,
			Rank::Ten,
			Rank::Nine,
			Rank::Eight,
			Rank::Two,
		];
		let suits = [
			Suit::Spades,
			Suit::Hearts,
			Suit::Clubs,
			Suit::Diamonds,
			Suit::Spades,
			Suit::Hearts,
			Suit::Clubs,
			Suit::Diamonds,
		];
		for i in 0..8 {
			g.areas.hand.cards[i].rank = ranks[i];
			g.areas.hand.cards[i].suit = suits[i];
			g.areas.hand.cards[i].enhancement = Enhancement::Base;
			g.areas.hand.cards[i].core.edition = None;
			g.areas.hand.cards[i].seal = None;
		}
		g.areas.hand.cards[7].enhancement = Enhancement::Glass;
		g.areas.hand.cards[7].core.edition = Some(Edition::Polychrome);
		// Base High Card L1 = 5x1; Ace = 16x1 = 16; Poly Glass 2 = (5+2+10?) -> Glass x2, Poly x1.5 = 7 * 3 = 21.
		g.blind.chips = 20.0;
		let (mut pp, mut tc, mut pm) = zero_bufs();
		write_tactical_preview(&g, true, &mut pp, &mut tc, &mut pm);
		assert_eq!(tc[0], 1.0, "Tier-0 must detect lethal Polychrome Glass 2");
		let hc_row = &pm[(HandType::HighCard as usize) * PLAY_MASKS_F..(HandType::HighCard as usize + 1) * PLAY_MASKS_F];
		assert_eq!(hc_row[7], 1.0, "HighCard mask must select Polychrome Glass 2 at idx 7");
		assert_eq!(hc_row[0], 0.0);

		// Case 2: Multiple lethal Pairs -> choose the Pair of 2s so the Blue-Seal King stays in hand.
		let mut g2 = Game::new_run("TAC_TIER0_SEAL", Back::Red, Stake::White);
		g2.step(Action::SelectBlind).unwrap();
		g2.areas.hand.cards[0].rank = Rank::King;
		g2.areas.hand.cards[0].suit = Suit::Spades;
		g2.areas.hand.cards[0].seal = Some(Seal::Blue);
		g2.areas.hand.cards[1].rank = Rank::King;
		g2.areas.hand.cards[1].suit = Suit::Hearts;
		g2.areas.hand.cards[2].rank = Rank::Two;
		g2.areas.hand.cards[2].suit = Suit::Clubs;
		g2.areas.hand.cards[3].rank = Rank::Two;
		g2.areas.hand.cards[3].suit = Suit::Diamonds;
		for i in 4..8 {
			g2.areas.hand.cards[i].rank = [Rank::Four, Rank::Six, Rank::Eight, Rank::Ten][i - 4];
			g2.areas.hand.cards[i].suit = suits[i];
			g2.areas.hand.cards[i].seal = None;
		}
		g2.blind.chips = 20.0; // Both Pair of Kings and Pair of 2s are lethal.
		write_tactical_preview(&g2, true, &mut pp, &mut tc, &mut pm);
		let pair_row = &pm[(HandType::Pair as usize) * PLAY_MASKS_F..(HandType::Pair as usize + 1) * PLAY_MASKS_F];
		assert_eq!(pair_row[2], 1.0, "Pair of 2s should be chosen as lethal play");
		assert_eq!(pair_row[3], 1.0);
		assert_eq!(pair_row[0], 0.0, "Blue Seal King must remain held in hand");
	}

	#[test]
	fn wee_and_square_scaling_tiebreaks() {
		// Case 1: Wee prefers Pair of 2s over Pair of 5s (within 10% non-lethal or both lethal).
		let mut g = Game::new_run("TAC_WEE", Back::Red, Stake::White);
		g.step(Action::SelectBlind).unwrap();
		g.areas.jokers.clear();
		g.inject(crate::inject::Inject::joker(Joker::Wee));
		let suits = [
			Suit::Spades,
			Suit::Hearts,
			Suit::Clubs,
			Suit::Diamonds,
			Suit::Spades,
			Suit::Hearts,
			Suit::Clubs,
			Suit::Diamonds,
		];
		let ranks = [Rank::Five, Rank::Five, Rank::Two, Rank::Two, Rank::Three, Rank::Six, Rank::Eight, Rank::Ten];
		for i in 0..8 {
			let c = &mut g.areas.hand.cards[i];
			c.rank = ranks[i];
			c.suit = suits[i];
			c.enhancement = Enhancement::Base;
			c.core.edition = None;
			c.seal = None;
			c.core.debuff = false;
			c.core.face_down = false;
		}
		// Non-lethal high blind (both Pair of 5s ~40 and Pair of 2s ~40 are close? With Wee +8*2 on 2s, Pair of 2s is actually higher/equal!).
		g.blind.chips = 1_000_000.0;
		let (mut pp, mut tc, mut pm) = zero_bufs();
		write_tactical_preview(&g, true, &mut pp, &mut tc, &mut pm);
		let pair_row = &pm[(HandType::Pair as usize) * PLAY_MASKS_F..(HandType::Pair as usize + 1) * PLAY_MASKS_F];
		assert_eq!(pair_row[2], 1.0, "Wee must choose Pair of 2s (idx 2,3)");
		assert_eq!(pair_row[3], 1.0);
		assert_eq!(pair_row[0], 0.0);

		// Case 2: Square prefers 4-card Pair over 2-card Pair when both lethal (equal held value).
		let mut g2 = Game::new_run("TAC_SQUARE", Back::Red, Stake::White);
		g2.step(Action::SelectBlind).unwrap();
		g2.areas.jokers.clear();
		g2.inject(crate::inject::Inject::joker(Joker::Square));
		let r2 = [Rank::King, Rank::King, Rank::Three, Rank::Five, Rank::Seven, Rank::Nine, Rank::Jack, Rank::Ace];
		for i in 0..8 {
			let c = &mut g2.areas.hand.cards[i];
			c.rank = r2[i];
			c.suit = suits[i];
			c.enhancement = Enhancement::Base;
			c.core.edition = None;
			c.seal = None;
			c.core.debuff = false;
			c.core.face_down = false;
		}
		g2.blind.chips = 20.0;
		write_tactical_preview(&g2, true, &mut pp, &mut tc, &mut pm);
		let pair_row2 = &pm[(HandType::Pair as usize) * PLAY_MASKS_F..(HandType::Pair as usize + 1) * PLAY_MASKS_F];
		let n_sel: usize = pair_row2.iter().filter(|&&v| v > 0.5).count();
		assert_eq!(n_sel, 4, "Square must prefer 4-card Pair when both lethal, got {n_sel}");
	}
}
