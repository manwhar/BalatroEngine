//! Modular Rust combat solver (Phase E1.5 -> Phase E2 foundation).
//!
//! Eliminates tactical combat execution errors (`SelectingHand`) and aligns
//! phase-dependent utility jokers (`BlindSelect`, `Shop` exit, `Discard`,
//! `Play`) using zero-peeking remaining-deck statistics, exact multivariate
//! hypergeometric out-probabilities, fast joker-aware scoring, and
//! [`Game::preview_play`]-verified `$J_{\text{combat}}$` optimization.

pub mod bucket;
pub mod discard;
pub mod fast_score;
pub mod play;

use crate::balatro::{
	ACT_DISCARD, ACT_END_SHOP, ACT_PLAY, ACT_PLAY_HAND, ACT_REORDER_JOKERS, ACT_SELECT_BLIND,
	MAX_HAND, MAX_PICKS, N_ACTIONS, N_HANDS,
};
use crate::card::{CardMask, PlayingCard};
use crate::data::{BlindKind, Enhancement, HandType, Joker, Rank};
use crate::game::{Game, Phase, Scratch, State};
use crate::num;
use crate::obs::Scenarios;
use crate::obs::candidates::preview_in;
use crate::rng;

use bucket::{KnownDeck, splitmix64};
use discard::{evaluate_best_discard, find_safe_farm_discard_when_lethal};
use fast_score::ScoreEnv;
use play::{
	PlayCand, apply_play_order_in_scratch, best_play_joker_reorder, encode_play_action_picks,
	eval_play_picks, evaluate_plays, phase_utility_swap_picks, picks_to_ordered,
};

/// Canonical column count for neural counterfactual combat weights `[v0_clear, w_dollar, w_blue_seal, w_purple_seal, w_scale_tick, safety_delta_p]`.
pub const COMBAT_WEIGHT_COLS: usize = 6;
/// Extended column count also overriding `[w_copy_card, w_glass_break]`.
pub const COMBAT_WEIGHT_FULL_COLS: usize = 8;

/// Marginal post-blind continuation weights for `$J_{\text{combat}}$`.
///
/// Phase E1.5 populates run-aware calibrated defaults via
/// [`CombatEconWeights::from_game`]; Phase E2 plugs batched neural critic
/// finite-differences straight into the same struct.
#[derive(Clone, Copy, Debug)]
pub struct CombatEconWeights {
	/// Baseline continuation `P(win | clear)` at post-blind.
	pub v0_clear: f64,
	/// Marginal `dV / d$` accounting for interest steps up to cap.
	pub w_dollar: f64,
	/// Marginal value of generating a Planet card via held Blue Seal.
	pub w_blue_seal: f64,
	/// Marginal value of generating a Tarot card via Purple Seal discard.
	pub w_purple_seal: f64,
	/// Marginal value per permanent Joker scaling tick (+Mult / +Chips / +xMult).
	pub w_scale_tick: f64,
	/// Marginal value of duplicating a strong card (DNA) or gaining Spectral/thin (Sixth Sense).
	pub w_copy_card: f64,
	/// Expected risk penalty per Glass card risked when a safe alternative exists.
	pub w_glass_break: f64,
	/// Hard survival tolerance when `max P(clear) < 0.98`.
	pub safety_delta_p: f64,
}

impl CombatEconWeights {
	/// Derives calibrated run-context weights directly from public state `g`.
	#[must_use]
	pub fn from_game(g: &Game) -> CombatEconWeights {
		let ante = f64::from(g.run.ante.clamp(1, 16));
		let v0_clear = if ante <= 2.0 {
			0.55
		} else if ante <= 5.0 {
			0.65
		} else {
			0.78
		};

		let interest_max = g.run.interest_cap.max(25.0);
		let below_cap = g.run.dollars < interest_max;
		let has_vagabond = g
			.areas
			.jokers
			.iter()
			.any(|j| !j.core.debuff && j.is_joker(Joker::Vagabond));
		let cons_room = g.areas.consumables.len()
			< num::trunc(g.areas.limits.consumables.limit).max(1);

		let w_dollar = if has_vagabond && cons_room && g.run.dollars <= 4.0 {
			0.002 // Keep cash modest while Vagabond farms Tarots cleanly
		} else if below_cap {
			0.014
		} else {
			0.006
		};

		let w_blue_seal = if cons_room { 0.028 } else { 0.008 };
		let w_purple_seal = if cons_room { 0.030 } else { 0.0 };
		let w_scale_tick = if ante <= 4.0 { 0.008 } else { 0.004 };
		let w_copy_card = if ante <= 6.0 { 0.032 } else { 0.015 };
		let w_glass_break = 0.007;

		CombatEconWeights {
			v0_clear,
			w_dollar,
			w_blue_seal,
			w_purple_seal,
			w_scale_tick,
			w_copy_card,
			w_glass_break,
			safety_delta_p: 0.008,
		}
	}

	/// Builds heuristic `CombatEconWeights::from_game(g)` and safely overrides
	/// fields from a slice of length 6 or 8 (`NaN`/non-finite keep defaults).
	#[must_use]
	pub fn from_game_with_slice(g: &Game, row: &[f64]) -> CombatEconWeights {
		let mut w = Self::from_game(g);
		if let Some(&v) = row.first()
			&& v.is_finite()
		{
			w.v0_clear = v.clamp(0.01, 0.999);
		}
		if let Some(&v) = row.get(1)
			&& v.is_finite()
		{
			w.w_dollar = v.clamp(0.0, 0.15);
		}
		if let Some(&v) = row.get(2)
			&& v.is_finite()
		{
			w.w_blue_seal = v.clamp(0.0, 0.25);
		}
		if let Some(&v) = row.get(3)
			&& v.is_finite()
		{
			w.w_purple_seal = v.clamp(0.0, 0.25);
		}
		if let Some(&v) = row.get(4)
			&& v.is_finite()
		{
			w.w_scale_tick = v.clamp(0.0, 0.15);
		}
		if let Some(&v) = row.get(5)
			&& v.is_finite()
		{
			w.safety_delta_p = v.clamp(0.001, 0.25);
		}
		if let Some(&v) = row.get(6)
			&& v.is_finite()
		{
			w.w_copy_card = v.clamp(0.0, 0.25);
		}
		if let Some(&v) = row.get(7)
			&& v.is_finite()
		{
			w.w_glass_break = v.clamp(0.0, 0.25);
		}
		w
	}
}

/// Action kind tag for solver override telemetry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverrideKind {
	UtilitySwap,
	Play,
	Discard,
	CombatReorder,
}

/// Solver decision returned when overriding or assisting the neural policy.
#[derive(Clone, Copy, Debug)]
pub struct CombatDecision {
	pub action: i32,
	pub picks: [i32; MAX_PICKS],
	pub kind: OverrideKind,
}

fn is_play_policy_action(act: i32) -> bool {
	let Ok(u) = usize::try_from(act) else {
		return false;
	};
	u == ACT_PLAY || (ACT_PLAY_HAND..ACT_PLAY_HAND + N_HANDS - 1).contains(&u)
}

fn is_combat_policy_action(act: i32) -> bool {
	let Ok(u) = usize::try_from(act) else {
		return false;
	};
	u == ACT_DISCARD || u == ACT_REORDER_JOKERS || is_play_policy_action(act)
}

/// Selects the strongest guaranteed-lethal play (preferring `policy_action`'s `HandType`
/// within 0.015 utility to respect scaling/Telescope alignment) and reports `has_1hand_lethal`.
fn select_lethal_aligned_play(
	plays: &[PlayCand], w: &CombatEconWeights, policy_action: i32, hands_left: f64, need: f64,
) -> (PlayCand, bool) {
	let mut best_play = plays[0].clone();
	let pol_ht_opt = usize::try_from(policy_action)
		.ok()
		.and_then(|u| (ACT_PLAY_HAND..ACT_PLAY_HAND + N_HANDS - 1).contains(&u).then(|| HandType::ALL[u - ACT_PLAY_HAND]));
	if need > 0.0
		&& best_play.min_score >= need
		&& let Some(pol_ht) = pol_ht_opt
		&& best_play.hand_type != pol_ht
	{
		let best_u = best_play.combat_utility(w, hands_left, need);
		if let Some(aligned) = plays.iter().find(|p| {
			p.hand_type == pol_ht
				&& p.min_score >= need
				&& !p.resets_bus
				&& !p.resets_obelisk
				&& p.combat_utility(w, hands_left, need) >= best_u - 0.015
		}) {
			best_play = aligned.clone();
		}
	}
	let has_1hand_lethal = need <= 0.0 || best_play.min_score >= need;
	(best_play, has_1hand_lethal)
}

/// Checks whether a single joker reorder unlocks a guaranteed 1-hand lethal among the top 3 plays.
fn try_unlock_lethal_reorder(
	g: &Game, senv: &ScoreEnv, plays: &[PlayCand], need: f64, hide_face_down: bool,
) -> Option<CombatDecision> {
	for p in plays.iter().take(3) {
		if let Some(rp) = best_play_joker_reorder(g, senv, p, need, hide_face_down) {
			let scenarios = Scenarios::new(g, 1);
			let mut scratch = Scratch::default();
			let copy = scratch.copy(scenarios.view(0), scenarios.alt(0));
			play::apply_joker_picks_in_scratch(copy, &rp);
			let rm = apply_play_order_in_scratch(copy, &p.ordered);
			if let Some(pr) = preview_in(copy, rm)
				&& !pr.score.is_nan()
				&& pr.score >= need
			{
				return Some(CombatDecision {
					action: num::id(ACT_REORDER_JOKERS),
					picks: rp,
					kind: OverrideKind::CombatReorder,
				});
			}
		}
	}
	None
}

/// Finalizes a chosen [`PlayCand`]: optionally runs `best_play_joker_reorder` first, else encodes `(ACT_PLAY*, picks)`.
fn finalize_play(
	g: &Game, senv: &ScoreEnv, cand: &PlayCand, need: f64, hide_face_down: bool,
	mask: &[u8; N_ACTIONS], can_reorder: bool,
) -> CombatDecision {
	if can_reorder
		&& let Some(rp) = best_play_joker_reorder(g, senv, cand, need, hide_face_down)
	{
		return CombatDecision {
			action: num::id(ACT_REORDER_JOKERS),
			picks: rp,
			kind: OverrideKind::CombatReorder,
		};
	}
	let (act, picks) = encode_play_action_picks(g, mask, cand.hand_type, &cand.ordered);
	CombatDecision {
		action: act,
		picks,
		kind: OverrideKind::Play,
	}
}

fn has_dna_or_sixth_opp(g: &Game, senv: &ScoreEnv, hide_face_down: bool) -> bool {
	if g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::Dna)) {
		return true;
	}
	senv.cons_room
		&& g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::SixthSense))
		&& g.areas.hand.cards.iter().any(|c| {
			let visible = !(hide_face_down && c.core.face_down);
			visible && !c.core.debuff && !c.is_stone() && c.rank == Rank::Six
		})
}

/// Solves a single step for `g` in **full combat oracle mode** (Phase E2 teacher / offline solver).
///
/// - On `ACT_SELECT_BLIND` and `ACT_END_SHOP`, inserts safe phase-aligned
///   `Blueprint` / `Brainstorm` utility swaps when `!jokers_reordered`.
/// - On `State::SelectingHand` whenever the neural policy chooses a combat action
///   (`PLAY*`, `DISCARD`, or `REORDER_JOKERS`), runs exact lethal check + safe
///   farm + Hand-1 DNA/Sixth Sense + multi-hand vs exact hypergeometric
///   discard-for-outs + play card/joker ordering. Leaves `USE_CONS_*` and
///   `SELL_*` under policy control.
#[must_use]
pub fn solve_combat_step(
	g: &Game, hide_face_down: bool, jokers_reordered: bool, mask: &[u8; N_ACTIONS],
	policy_action: i32, weights_opt: Option<CombatEconWeights>,
) -> Option<CombatDecision> {
	if g.is_terminal() {
		return None;
	}

	// 1. Pre-blind / End-shop Blueprint/Brainstorm utility alignment.
	if matches!(g.flow.phase, Phase::BlindSelect | Phase::Shop)
		&& (policy_action == num::id(ACT_SELECT_BLIND) || policy_action == num::id(ACT_END_SHOP))
	{
		if let Some(picks) = phase_utility_swap_picks(
			g,
			hide_face_down,
			jokers_reordered,
			mask[ACT_REORDER_JOKERS] != 0,
			policy_action,
			None,
		) {
			return Some(CombatDecision {
				action: num::id(ACT_REORDER_JOKERS),
				picks,
				kind: OverrideKind::UtilitySwap,
			});
		}
		return None;
	}

	if g.flow.state != State::SelectingHand || !is_combat_policy_action(policy_action) {
		return None;
	}

	let nh = g.areas.hand.cards.len().min(MAX_HAND);
	if nh == 0 {
		return None;
	}

	let w = weights_opt.unwrap_or_else(|| CombatEconWeights::from_game(g));
	let senv = ScoreEnv::from_game(g, hide_face_down);
	let kd = KnownDeck::from_game(g, hide_face_down);
	let need = (g.blind.chips - g.round.chips).max(0.0);
	let hands_left = g.round.hands_left.max(1.0);
	let discards_left = g.round.discards_left.max(0.0);
	let can_reorder = !jokers_reordered && mask[ACT_REORDER_JOKERS] != 0;

	// 2. Evaluate top diverse play candidates via fast rank + exact Game::preview_play.
	let plays = evaluate_plays(g, &senv, &w, hide_face_down);
	if plays.is_empty() {
		// Fall back safely if all plays blocked or only discards exist.
		if discards_left > 0.0
			&& mask[ACT_DISCARD] != 0
			&& let Some(dc) = evaluate_best_discard(g, &senv, &kd, hide_face_down, &w)
		{
			return Some(finalize_discard(g, hide_face_down, jokers_reordered, can_reorder, dc.mask));
		}
		return None;
	}

	// 3. Identify best guaranteed 1-hand lethal play (respecting policy's HandType on ties to keep scaling/Telescope alignment).
	let (best_play, has_1hand_lethal) =
		select_lethal_aligned_play(&plays, &w, policy_action, hands_left, need);

	// Even when current best isn't lethal yet, check whether a single joker reorder turns
	// the strongest candidate into guaranteed 1-hand lethal!
	if !has_1hand_lethal
		&& can_reorder
		&& let Some(dec) = try_unlock_lethal_reorder(g, &senv, &plays, need, hide_face_down)
	{
		return Some(dec);
	}

	// 4. Hand 1 special trigger check: DNA / Sixth Sense when hands_left >= 2 and remaining hand safely clears!
	if g.round.hands_played < 0.5
		&& hands_left >= 2.0
		&& !senv.has_hidden_joker
		&& let Some(sp_play) = try_hand1_dna_or_sixth(g, &senv, &plays, need, &w, hide_face_down)
	{
		return Some(finalize_play(g, &senv, &sp_play, need, hide_face_down, mask, can_reorder));
	}

	// 5. Regime A: Guaranteed 1-hand lethal ALREADY in hand!
	if has_1hand_lethal {
		// Before executing lethal, check if we can take a 100% death-proof farm discard
		// (Purple Seal, Mail-In Rebate, Trading Card, Burnt Joker, Faceless, Castle, Hit the Road).
		if discards_left > 0.0
			&& mask[ACT_DISCARD] != 0
			&& let Some(farm) =
				find_safe_farm_discard_when_lethal(g, &senv, &kd, &best_play, hide_face_down, &w)
		{
			return Some(finalize_discard(
				g,
				hide_face_down,
				jokers_reordered,
				can_reorder,
				farm.mask,
			));
		}
		// When >=2 hands remain and the policy intentionally chose DISCARD (e.g., digging for Gold/Blue Seal/Vagabond),
		// preserve its farming discard rather than forcing premature blind termination.
		if policy_action == num::id(ACT_DISCARD)
			&& hands_left >= 2.0
			&& discards_left > 0.0
			&& mask[ACT_DISCARD] != 0
		{
			return None;
		}
		return Some(finalize_play(g, &senv, &best_play, need, hide_face_down, mask, can_reorder));
	}

	solve_regime_b(
		g,
		&senv,
		&kd,
		&plays,
		best_play,
		mask,
		policy_action,
		jokers_reordered,
		can_reorder,
		hide_face_down,
		&w,
	)
}

/// Regime B: No 1-hand lethal yet -> compare top PLAY vs best hypergeometric/CRN DISCARD.
#[expect(clippy::too_many_arguments, reason = "regime B multi-hand vs discard comparison")]
fn solve_regime_b(
	g: &Game, senv: &ScoreEnv, kd: &KnownDeck, plays: &[PlayCand], mut best_play: PlayCand,
	mask: &[u8; N_ACTIONS], policy_action: i32, jokers_reordered: bool, can_reorder: bool,
	hide_face_down: bool, w: &CombatEconWeights,
) -> Option<CombatDecision> {
	let need = (g.blind.chips - g.round.chips).max(0.0);
	let hands_left = g.round.hands_left.max(1.0);
	let discards_left = g.round.discards_left.max(0.0);
	let disc_opt = if discards_left > 0.0 && mask[ACT_DISCARD] != 0 {
		evaluate_best_discard(g, senv, kd, hide_face_down, w)
	} else {
		None
	};

	if hands_left <= 1.0 {
		if let Some(dc) = disc_opt {
			let play_p = best_play.p_clear.clamp(0.0, 1.0);
			let disc_wins = if play_p < 1e-6 {
				!best_play.score_chance || dc.p_clear_1hand > 0.0 || dc.expected_best_score > best_play.mean_score
			} else {
				dc.p_clear_1hand > play_p + 0.015
			};
			if disc_wins {
				return Some(finalize_discard(g, hide_face_down, jokers_reordered, can_reorder, dc.mask));
			}
		}
		return Some(finalize_play(g, senv, &best_play, need, hide_face_down, mask, can_reorder));
	}

	let (best_p_idx, play_multi_p, play_multi_u) =
		best_multi_hand_play(g, senv, kd, plays, need, hands_left, discards_left, hide_face_down, w);
	best_play = plays[best_p_idx].clone();

	if let Some(dc) = disc_opt {
		let has_disc_penalty = !senv.has_hidden_joker
			&& g.areas.jokers.iter().any(|j| {
				!j.core.debuff
					&& matches!(
						j.joker(),
						Some(Joker::GreenJoker | Joker::Ramen | Joker::Banner | Joker::DelayedGrat)
					)
			});
		let n_face_down = g
			.areas
			.hand
			.cards
			.iter()
			.filter(|c| hide_face_down && c.core.face_down)
			.count();
		let has_purple_room = senv.cons_room
			&& g.areas.hand.cards.iter().any(|c| {
				!(hide_face_down && c.core.face_down)
					&& !c.core.debuff
					&& c.seal == Some(crate::data::Seal::Purple)
			});
		let has_disc_benefit = n_face_down >= 2
			|| has_purple_room
			|| (!senv.has_hidden_joker
				&& g.areas.jokers.iter().any(|j| {
					!j.core.debuff
						&& (matches!(
							j.joker(),
							Some(Joker::Yorick | Joker::Mail | Joker::Burnt | Joker::Trading | Joker::Castle | Joker::HitTheRoad | Joker::Faceless)
						) || (j.is_joker(Joker::MysticSummit) && discards_left <= 2.0))
				}));
		let per_hand_pace = need / hands_left.max(1.0);

		if policy_action == num::id(ACT_DISCARD) {
			let safe_no_benefit_play = !has_disc_benefit
				&& best_play.mean_score >= 0.75 * need
				&& play_multi_p >= 0.995;
			if !safe_no_benefit_play {
				return Some(finalize_discard(g, hide_face_down, jokers_reordered, can_reorder, dc.mask));
			}
			return Some(finalize_play(g, senv, &best_play, need, hide_face_down, mask, can_reorder));
		}

		let on_pace_w_penalty = has_disc_penalty && best_play.mean_score >= 0.55 * per_hand_pace;
		let tol = w.safety_delta_p;
		let safety_violation = dc.p_clear_multi + tol < play_multi_p;
		let weak_pace_discard = best_play.mean_score < 0.50 * per_hand_pace
			&& !safety_violation
			&& dc.expected_best_score >= (best_play.mean_score * 1.45).max(best_play.mean_score + 25.0)
			&& !has_disc_penalty;
		let econ_special_discard = (dc.econ_gain + dc.scale_gain - dc.lost_held_cost) >= 0.025
			&& !safety_violation
			&& !has_disc_penalty;

		if on_pace_w_penalty {
			if play_multi_p < 0.82 && dc.p_clear_multi > play_multi_p + 0.08 && dc.j_combat > play_multi_u {
				return Some(finalize_discard(g, hide_face_down, jokers_reordered, can_reorder, dc.mask));
			}
		} else if best_play.mean_score < 0.65 * per_hand_pace {
			if !safety_violation
				&& (weak_pace_discard
					|| econ_special_discard
					|| (dc.p_clear_multi > play_multi_p + 0.03 && dc.j_combat > play_multi_u + 1e-4))
			{
				return Some(finalize_discard(g, hide_face_down, jokers_reordered, can_reorder, dc.mask));
			}
			if play_multi_p < 0.88 && dc.p_clear_multi > play_multi_p + 0.04 {
				return Some(finalize_discard(g, hide_face_down, jokers_reordered, can_reorder, dc.mask));
			}
		} else if (best_play.mean_score < 0.75 * per_hand_pace || hands_left <= 1.5)
			&& (((play_multi_p < 0.85 || hands_left <= 1.5)
				&& dc.p_clear_1hand > best_play.p_clear + 0.10
				&& dc.p_clear_multi >= play_multi_p)
				|| (play_multi_p < 0.75 && dc.p_clear_multi > play_multi_p + 0.08)
				|| (econ_special_discard && best_play.mean_score < 0.85 * per_hand_pace))
		{
			return Some(finalize_discard(g, hide_face_down, jokers_reordered, can_reorder, dc.mask));
		}
	}

	Some(finalize_play(g, senv, &best_play, need, hide_face_down, mask, can_reorder))
}

#[expect(clippy::too_many_arguments, reason = "last-hand surgical rescue helper")]
fn solve_guarded_last_hand(
	g: &Game, senv: &ScoreEnv, plays: &[PlayCand], mask: &[u8; N_ACTIONS], policy_action: i32,
	pol_picks: &[i32; MAX_PICKS], pol_mask: CardMask, jokers_reordered: bool, can_reorder: bool,
	hide_face_down: bool, w: &CombatEconWeights,
) -> Option<CombatDecision> {
	let need = (g.blind.chips - g.round.chips).max(0.0);
	let hands_left = g.round.hands_left.max(1.0);
	let discards_left = g.round.discards_left.max(0.0);
	let (pol_min, pol_mean, pol_p) = eval_play_picks(g, senv, pol_picks, need, hide_face_down)
		.map_or((0.0, 0.0, 0.0), |(_, mn, me, pc)| (mn, me, pc));
	if pol_min >= need {
		return None;
	}
	if !plays.is_empty() {
		let (best_play, has_1hand_lethal) =
			select_lethal_aligned_play(plays, w, policy_action, hands_left, need);
		if has_1hand_lethal {
			return Some(finalize_play(g, senv, &best_play, need, hide_face_down, mask, can_reorder));
		}
		if can_reorder && let Some(dec) = try_unlock_lethal_reorder(g, senv, plays, need, hide_face_down) {
			return Some(dec);
		}
	}
	if discards_left > 0.0 && mask[ACT_DISCARD] != 0 {
		let kd = KnownDeck::from_game(g, hide_face_down);
		if let Some(dc) = evaluate_best_discard(g, senv, &kd, hide_face_down, w) {
			let disc_wins = if pol_p < 1e-6 {
				dc.p_clear_1hand > 0.0 || dc.expected_best_score > pol_mean
			} else {
				dc.p_clear_1hand > pol_p + 0.015
			};
			if disc_wins {
				return Some(finalize_discard(g, hide_face_down, jokers_reordered, can_reorder, dc.mask));
			}
		}
	}
	if discards_left <= 0.0
		&& !plays.is_empty()
		&& (plays[0].p_clear > pol_p + 0.02
			|| (pol_p < 1e-6 && plays[0].mean_score > pol_mean * 1.15 && plays[0].mask != pol_mask))
	{
		return Some(finalize_play(g, senv, &plays[0], need, hide_face_down, mask, can_reorder));
	}
	None
}

/// Phase E1.5 policy-aligned combat solver entry point for live evaluation & self-play.
///
/// - When `full_combat` is `true`, OR outside `SelectingHand` (`BlindSelect`/`Shop` utility swaps),
///   OR when no concrete `policy_picks` are provided (`None` or `picks[0] < 0`), delegates directly
///   to full [`solve_combat_step`].
/// - When `full_combat` is `false` and the policy provides concrete `SelectingHand` picks,
///   applies strictly policy-synergistic surgical tactical upgrades without disturbing learned
///   multi-hand economy/scaling/shop rhythms:
///   1. Hand-1 `DNA` / `Sixth Sense` solo activation when remaining hand safely clears.
///   2. Last-hand (`hands_left <= 1`) missed lethal fix (or discard rescue / last-ditch upgrade if not clearing).
///   3. Early-ante (`ante <= 2`) or `Trading Card` Discard-1 non-lethal discard refinement.
#[must_use]
#[expect(clippy::too_many_arguments, reason = "policy action+picks+full_combat override entrypoint")]
pub fn solve_combat_step_with_picks(
	g: &Game, hide_face_down: bool, jokers_reordered: bool, mask: &[u8; N_ACTIONS],
	policy_action: i32, policy_picks: Option<[i32; MAX_PICKS]>, full_combat: bool,
	weights_opt: Option<CombatEconWeights>,
) -> Option<CombatDecision> {
	solve_combat_step_with_mode(
		g,
		hide_face_down,
		jokers_reordered,
		mask,
		policy_action,
		policy_picks,
		full_combat,
		weights_opt,
		false,
	)
}

/// Same as [`solve_combat_step_with_picks`], with `fast_guard = true` skipping the expensive
/// Ante `<= 2` CRN-24 `solve_regime_b` discard simulation (retaining utility swaps, `DNA`/`Sixth`,
/// `h == 1` lethal/rescue, and `Trading Card` Disc-1 triggers for 5x+ rollout throughput).
#[must_use]
#[expect(clippy::too_many_arguments, reason = "policy action+picks+full_combat+fast_guard entrypoint")]
pub fn solve_combat_step_with_mode(
	g: &Game, hide_face_down: bool, jokers_reordered: bool, mask: &[u8; N_ACTIONS],
	policy_action: i32, policy_picks: Option<[i32; MAX_PICKS]>, full_combat: bool,
	weights_opt: Option<CombatEconWeights>, fast_guard: bool,
) -> Option<CombatDecision> {
	if g.is_terminal() {
		return None;
	}
	let pol_picks = match policy_picks {
		Some(pk) if !full_combat && pk[0] >= 0 && g.flow.state == State::SelectingHand => pk,
		_ => {
			return solve_combat_step(
				g,
				hide_face_down,
				jokers_reordered,
				mask,
				policy_action,
				weights_opt,
			);
		}
	};

	if !is_combat_policy_action(policy_action) || policy_action == num::id(ACT_REORDER_JOKERS) {
		return None;
	}
	let nh = g.areas.hand.cards.len().min(MAX_HAND);
	if nh == 0 {
		return None;
	}

	let pol_is_play = is_play_policy_action(policy_action);
	let pol_is_disc = policy_action == num::id(ACT_DISCARD);
	let need = (g.blind.chips - g.round.chips).max(0.0);
	let hands_left = g.round.hands_left.max(1.0);
	let discards_left = g.round.discards_left.max(0.0);
	let can_reorder = !jokers_reordered && mask[ACT_REORDER_JOKERS] != 0;
	let senv = ScoreEnv::from_game(g, hide_face_down);

	let want_dna_sixth = g.round.hands_played < 0.5
		&& hands_left >= 2.0
		&& !senv.has_hidden_joker
		&& has_dna_or_sixth_opp(g, &senv, hide_face_down);
	let want_last_hand = pol_is_play && hands_left <= 1.0 && need > 0.0;
	let has_trading_disc1 = discards_left > 0.0
		&& mask[ACT_DISCARD] != 0
		&& g.round.discards_used < 0.5
		&& !senv.has_hidden_joker
		&& g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::Trading));
	let want_disc_refine = pol_is_disc
		&& discards_left > 0.0
		&& mask[ACT_DISCARD] != 0
		&& ((!fast_guard && g.run.ante <= 2) || has_trading_disc1);

	if !want_dna_sixth && !want_last_hand && !want_disc_refine {
		return None;
	}

	let w = weights_opt.unwrap_or_else(|| CombatEconWeights::from_game(g));
	let (pol_mask, _) = picks_to_ordered(g, &pol_picks);
	let plays = evaluate_plays(g, &senv, &w, hide_face_down);

	// 1. Hand 1 DNA / Sixth Sense solo trigger (safe pace or disjoint lethal remaining).
	if want_dna_sixth
		&& let Some(sp_play) = try_hand1_dna_or_sixth(g, &senv, &plays, need, &w, hide_face_down)
		&& (!pol_is_play || pol_mask != sp_play.mask)
	{
		return Some(finalize_play(g, &senv, &sp_play, need, hide_face_down, mask, can_reorder));
	}

	// 2. Last hand (`hands_left <= 1`) safety net: fix missed lethal or hopeless-play discard rescue.
	if want_last_hand
		&& let Some(dec) = solve_guarded_last_hand(
			g,
			&senv,
			&plays,
			mask,
			policy_action,
			&pol_picks,
			pol_mask,
			jokers_reordered,
			can_reorder,
			hide_face_down,
			&w,
		)
	{
		return Some(dec);
	}

	// 3. Early-ante (`<= 2`) & Trading Card Discard-1 non-lethal discard refinement.
	if want_disc_refine {
		let has_1hand_lethal = need <= 0.0 || plays.first().is_some_and(|p| p.min_score >= need);
		let kd = KnownDeck::from_game(g, hide_face_down);
		if !fast_guard && g.run.ante <= 2 && !has_1hand_lethal && !plays.is_empty() {
			let (best_play, _) =
				select_lethal_aligned_play(&plays, &w, policy_action, hands_left, need);
			if let Some(dec) = solve_regime_b(
				g,
				&senv,
				&kd,
				&plays,
				best_play,
				mask,
				policy_action,
				jokers_reordered,
				can_reorder,
				hide_face_down,
				&w,
			) && dec.kind == OverrideKind::Discard
				&& picks_to_ordered(g, &dec.picks).0 != pol_mask
			{
				return Some(dec);
			}
		}
		if has_trading_disc1 {
			if has_1hand_lethal && !plays.is_empty() {
				let (best_play, _) =
					select_lethal_aligned_play(&plays, &w, policy_action, hands_left, need);
				if let Some(farm) =
					find_safe_farm_discard_when_lethal(g, &senv, &kd, &best_play, hide_face_down, &w)
					&& farm.mask.len() == 1
					&& farm.mask != pol_mask
				{
					return Some(finalize_discard(g, hide_face_down, jokers_reordered, can_reorder, farm.mask));
				}
			} else if let Some(dc) = evaluate_best_discard(g, &senv, &kd, hide_face_down, &w)
				&& dc.mask.len() == 1
				&& dc.mask != pol_mask
			{
				return Some(finalize_discard(g, hide_face_down, jokers_reordered, can_reorder, dc.mask));
			}
		}
	}

	None
}

/// Wraps a chosen `discard_mask`: inserts a `Mail` / `Burnt` / `Faceless` copier
/// swap first if beneficial and legal, otherwise returns `(ACT_DISCARD, picks)`.
fn finalize_discard(
	g: &Game, hide_face_down: bool, jokers_reordered: bool, can_reorder: bool,
	discard_mask: CardMask,
) -> CombatDecision {
	if can_reorder
		&& let Some(rp) = phase_utility_swap_picks(
			g,
			hide_face_down,
			jokers_reordered,
			true,
			num::id(ACT_DISCARD),
			Some(discard_mask),
		) {
		return CombatDecision {
			action: num::id(ACT_REORDER_JOKERS),
			picks: rp,
			kind: OverrideKind::UtilitySwap,
		};
	}
	let mut picks = [-1i32; MAX_PICKS];
	let mut k = 0usize;
	for idx in discard_mask.indices() {
		if k < MAX_PICKS && !g.areas.hand.cards[idx].forced.is_locked() {
			picks[k] = num::id(idx);
			k += 1;
		}
	}
	CombatDecision {
		action: num::id(ACT_DISCARD),
		picks,
		kind: OverrideKind::Discard,
	}
}

/// Checks if a Hand 1 solo `DNA` copy target or `Sixth Sense` solo `6` can be
/// played while keeping remaining hand/discards at >= 98% survival (or exact lethal!).
fn try_hand1_dna_or_sixth(
	g: &Game, senv: &ScoreEnv, plays: &[PlayCand], need: f64, w: &CombatEconWeights,
	hide_face_down: bool,
) -> Option<PlayCand> {
	let specials: Vec<&PlayCand> = plays.iter().filter(|p| p.is_special_hand1 && p.mask.len() == 1).collect();
	if specials.is_empty() {
		return None;
	}
	let has_dna = g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::Dna));
	let has_sixth = senv.cons_room
		&& g.areas
			.jokers
			.iter()
			.any(|j| !j.core.debuff && j.is_joker(Joker::SixthSense));

	for sp in specials {
		let idx = sp.mask.lowest()?;
		let c = &g.areas.hand.cards[idx];
		if hide_face_down && c.core.face_down {
			continue;
		}
		let is_sixth_target = has_sixth && !c.core.debuff && !c.is_stone() && c.rank == Rank::Six;
		let is_good_dna_target = has_dna
			&& !c.core.debuff
			&& (c.enhancement != Enhancement::Base
				|| c.core.edition.is_some()
				|| c.seal.is_some()
				|| c.rank >= Rank::Queen
				|| (c.rank == Rank::Two
					&& g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::Wee))));
		let is_any_dna_target = has_dna && !c.core.debuff;

		if !(is_sixth_target
			|| is_good_dna_target
			|| (is_any_dna_target && g.round.discards_left >= 1.0))
		{
			continue;
		}
		// Never break Mouth into HighCard when HighCard isn't strong enough unless lethal remains!
		let rem_need = (need - sp.min_score).max(0.0);
		if rem_need <= 0.0 {
			return Some((*sp).clone());
		}
		if g.blind.active(BlindKind::Mouth) {
			let hc_rem = plays
				.iter()
				.any(|p| p.hand_type == HandType::HighCard && (p.mask.bits() & sp.mask.bits()) == 0 && p.min_score >= rem_need);
			if !hc_rem {
				continue;
			}
		}

		// Disjoint lethal or high-pace safety check on kept cards `hand \ sp.mask`.
		let nh = g.areas.hand.cards.len().min(MAX_HAND);
		let mut disjoint_best = 0.0f64;
		for p in plays {
			if (p.mask.bits() & sp.mask.bits()) == 0 && !debuffs_or_mouth_conflict(g, sp, p) {
				if p.min_score >= rem_need {
					return Some((*sp).clone());
				}
				disjoint_best = disjoint_best.max(p.mean_score);
			}
		}
		// Safe pace margin when hands_left >= 3 or strong remaining play + discards exist.
		let safe_pace = g.round.hands_left >= 3.0
			&& (disjoint_best >= 0.65 * (rem_need / (g.round.hands_left - 1.0).max(1.0)));
		let very_safe_2h = nh >= 6
			&& is_sixth_target
			&& disjoint_best >= 0.85 * rem_need;
		let _ = w.w_copy_card;
		if safe_pace || very_safe_2h {
			return Some((*sp).clone());
		}
	}
	None
}

fn debuffs_or_mouth_conflict(g: &Game, first: &PlayCand, second: &PlayCand) -> bool {
	if g.blind.active(BlindKind::Mouth) && second.hand_type != first.hand_type {
		return true;
	}
	if g.blind.active(BlindKind::Eye) && second.hand_type == first.hand_type {
		return true;
	}
	false
}

/// Shared calibrated survival probability across remaining hands and discards.
#[must_use]
pub(crate) fn multi_hand_survival(
	p_1h: f64, mean_turn: f64, rem_need: f64, rem_hands: f64, rem_discards: f64,
) -> f64 {
	if rem_need <= 0.0 {
		return 1.0;
	}
	if rem_hands <= 1.0 && rem_discards <= 0.0 {
		return p_1h.clamp(0.0, 1.0);
	}
	let per_turn_pace = (mean_turn / rem_need).clamp(0.0, 1.0);
	// Cumulative future chip coverage accounting for subsequent hands (~0.65x first redraw) and discard value.
	let eff_hands = 1.0 + 0.65 * (rem_hands - 1.0).max(0.0) + 0.25 * rem_discards.max(0.0);
	let cum_coverage = (mean_turn * eff_hands / rem_need).clamp(0.0, 3.0);
	let step_hit =
		(0.50 * per_turn_pace + 0.25 * (cum_coverage - 0.85).clamp(0.0, 1.2)).clamp(0.0, 0.90);
	let rem_chances = (rem_hands + 0.60 * rem_discards).max(1.0);
	let mut miss = (1.0 - p_1h) * (1.0 - step_hit).powf(rem_chances);
	if cum_coverage >= 1.5 {
		let margin = 1.5 / cum_coverage;
		miss *= margin * margin;
	}
	p_1h.max(1.0 - miss).clamp(0.0, 0.9995)
}

/// Ranks top non-lethal play candidates by multi-hand survival + `$J_{\text{combat}}$`
/// using shared prefix-coupled CRN post-play draws (`hand \ P + draw`).
#[expect(clippy::too_many_arguments, reason = "evaluates multi-hand continuation on top play finalists")]
fn best_multi_hand_play(
	g: &Game, senv: &ScoreEnv, kd: &KnownDeck, plays: &[PlayCand], need: f64, hands_left: f64,
	discards_left: f64, hide_face_down: bool, w: &CombatEconWeights,
) -> (usize, f64, f64) {
	let nh = g.areas.hand.cards.len().min(MAX_HAND);
	let rem_h = (hands_left - 1.0).max(1.0);
	let hook = g.blind.active(BlindKind::Hook);
	let seed_base = rng::FNV_OFFSET_BASIS
		^ u64::try_from(g.run.round).unwrap_or(0).wrapping_mul(0x9e37_79b9_7f4a_7c15);

	// Always anchor multi-hand evaluation on the strongest-scoring non-lethal play (`base_idx`)
	// so `+econ` plays (e.g. Todo List High Card) cannot evict real hands from the baseline.
	let base_idx = plays
		.iter()
		.enumerate()
		.max_by(|(_, a), (_, b)| {
			a.p_clear
				.total_cmp(&b.p_clear)
				.then(a.mean_score.total_cmp(&b.mean_score))
		})
		.map_or(0, |(i, _)| i);

	// Select up to 10 diverse candidates: anchor first, then top shortest + max-cycle per (HandType, score).
	let mut cand_indices: Vec<usize> = Vec::with_capacity(10);
	cand_indices.push(base_idx);
	for (pi, p) in plays.iter().enumerate() {
		if cand_indices.len() >= 10 {
			break;
		}
		if cand_indices.contains(&pi) {
			continue;
		}
		let score_key = num::trunc(p.mean_score.max(0.0));
		let duplicate = cand_indices.iter().any(|&ci| {
			let prev = &plays[ci];
			prev.hand_type == p.hand_type
				&& (num::trunc(prev.mean_score.max(0.0)) == score_key)
				&& (p.econ_delta - prev.econ_delta).abs() < 0.01
				&& (p.held_value - prev.held_value).abs() < 0.01
				&& (p.scale_delta - prev.scale_delta).abs() < 0.01
		});
		if !duplicate {
			cand_indices.push(pi);
			// Also enqueue the longest safe kicker-cycle variant (e.g. 5-card cycle) of this exact hand!
			if cand_indices.len() < 10
				&& need > p.mean_score
				&& let Some((cyc_i, _)) = plays
					.iter()
					.enumerate()
					.filter(|&(qi, q)| {
						qi != pi
							&& q.hand_type == p.hand_type
							&& num::trunc(q.mean_score.max(0.0)) == score_key
							&& q.mask.len() > p.mask.len()
							&& q.held_value + 0.05 >= p.held_value
							&& q.econ_delta + 0.05 >= p.econ_delta
							&& !cand_indices.contains(&qi)
					})
					.max_by(|&(_, a), &(_, b)| a.mask.len().cmp(&b.mask.len()).then(a.mean_score.total_cmp(&b.mean_score)))
			{
				cand_indices.push(cyc_i);
			}
		}
	}

	let max_draw = cand_indices
		.iter()
		.map(|&pi| KnownDeck::next_draw_count(g, nh, plays[pi].mask.len(), false).min(kd.pop_len()))
		.max()
		.unwrap_or(0);
	let n_samples = 24usize;
	let shared_draws = kd.sample_crn_draws(max_draw, n_samples, seed_base);

	let mut best_idx = base_idx;
	let mut best_p_surv = -1.0f64;
	let mut best_rank_u = f64::NEG_INFINITY;
	let mut best_ext_u = f64::NEG_INFINITY;
	let mut senv_next = senv.clone();
	senv_next.hands_left_now = rem_h;

	let base_mean_ref = plays[base_idx].mean_score;
	let base_extra_ref = plays[base_idx].econ_delta * w.w_dollar
		+ plays[base_idx].scale_delta * w.w_scale_tick
		+ plays[base_idx].held_value * w.w_blue_seal * 0.5;
	let mut base_p_surv = 0.0f64;
	let mut base_next_1h = 0.0f64;
	let mut base_mean_next = base_mean_ref;

	for &pi in &cand_indices {
		let p = &plays[pi];
		let rem_need = (need - p.mean_score).max(0.0);
		if rem_need <= 0.0 {
			let saved_h = (hands_left - 1.0).max(0.0);
			let imm = p.econ_delta * w.w_dollar
				+ 0.5 * p.end_round_econ * w.w_dollar
				+ p.held_value * w.w_blue_seal * 0.5
				+ p.scale_delta * w.w_scale_tick
				- num::float(p.glass_count) * w.w_glass_break
				- if p.resets_bus { w.w_scale_tick * 4.0 } else { 0.0 }
				- if p.resets_obelisk { w.w_scale_tick * 6.0 } else { 0.0 }
				+ saved_h * w.w_dollar;
			let rank_u = w.v0_clear + imm + 0.26 * w.v0_clear;
			let ext_u = w.v0_clear + imm + 0.10 * w.v0_clear;
			if pi == base_idx || best_p_surv < 1.0 || (best_p_surv >= 1.0 && rank_u > best_rank_u) {
				best_p_surv = 1.0;
				best_rank_u = rank_u;
				best_ext_u = ext_u;
				best_idx = pi;
			}
			if pi == base_idx {
				base_p_surv = 1.0;
				base_next_1h = 1.0;
				base_mean_next = p.mean_score;
			}
			continue;
		}
		// Update Eye / Mouth constraints for future hands after playing `p.hand_type`.
		let mut future_g = g.clone();
		if !future_g.blind.disabled {
			match future_g.blind.kind {
				Some(BlindKind::Eye) => future_g.blind.eye_hands.insert(p.hand_type),
				Some(BlindKind::Mouth) => future_g.blind.only_hand = Some(p.hand_type),
				_ => {}
			}
		}
		senv_next.hands[p.hand_type].played += 1.0;
		senv_next.hands[p.hand_type].played_this_round += 1.0;

		let draw_n = KnownDeck::next_draw_count(g, nh, p.mask.len(), false).min(kd.pop_len());
		let mut sum_next = 0.0f64;
		let mut next_clears = 0usize;
		let mut drawn_hand: Vec<&PlayingCard> = Vec::with_capacity(nh + draw_n);

		for (si, draw_idxs) in shared_draws.iter().enumerate() {
			drawn_hand.clear();
			let mut kept_list: Vec<usize> = (0..nh).filter(|&i| !p.mask.contains(i)).collect();
			if hook && kept_list.len() > 2 {
				// Model The Hook randomly discarding 2 kept cards using CRN deterministically.
				let drop1 = num::pick(splitmix64(seed_base + num::index64(si) * 2), kept_list.len());
				kept_list.remove(drop1);
				let drop2 = num::pick(
					splitmix64(seed_base + num::index64(si) * 2 + 1),
					kept_list.len(),
				);
				kept_list.remove(drop2);
			} else if hook {
				kept_list.clear();
			}
			for i in kept_list {
				let c = &g.areas.hand.cards[i];
				if !(hide_face_down && c.core.face_down) {
					drawn_hand.push(c);
				}
			}
			for &di in draw_idxs.iter().take(draw_n) {
				drawn_hand.push(&kd.cards[di]);
			}

			let (n_exp, n_min) = eval_quick_best_next(&future_g, &senv_next, &drawn_hand, rem_need);
			sum_next += n_exp;
			if n_min >= rem_need {
				next_clears += 1;
			}
		}

		// Restore senv_next counters for next candidate play.
		senv_next.hands[p.hand_type].played = senv.hands[p.hand_type].played;
		senv_next.hands[p.hand_type].played_this_round = senv.hands[p.hand_type].played_this_round;

		let p_next_1h = num::float(next_clears) / num::float(n_samples);
		let mean_next = sum_next / num::float(n_samples);
		if pi == base_idx {
			base_next_1h = p_next_1h;
			base_mean_next = mean_next;
		}
		// Keep Hand-2 draw spikes from being multiplied verbatim across Hands 3+ in `multi_hand_survival`.
		let baseline_after_next = if pi == base_idx {
			mean_next
		} else {
			mean_next.min(base_mean_next.max(base_mean_ref) * 1.15)
		};
		let eff_next_turn = if rem_h <= 1.0 {
			mean_next
		} else {
			(mean_next + 0.65 * (rem_h - 1.0) * baseline_after_next) / (1.0 + 0.65 * (rem_h - 1.0))
		};
		let p_surv = multi_hand_survival(p_next_1h, eff_next_turn, rem_need, rem_h, discards_left);

		// Apples-to-apples expected remaining hands using identical 0.65 subsequent-hand decay.
		let extra_after_miss = if rem_need <= mean_next {
			1.0
		} else {
			1.0 + ((rem_need - mean_next) / (0.65 * baseline_after_next).max(1.0)).clamp(0.0, (rem_h - 1.0).max(0.0))
		};
		let exp_saved_hands =
			((hands_left - 2.0).max(0.0) * p_next_1h + (hands_left - 1.0 - extra_after_miss).max(0.0) * (1.0 - p_next_1h))
				.max(0.0);

		let pace_coverage = ((p.mean_score + rem_h * 0.65 * baseline_after_next) / need.max(1.0)).clamp(0.0, 2.0);
		let rem_pace_ok = (p.mean_score + rem_h * 0.65 * baseline_after_next) >= need * 1.35;
		let allow_econ_override = p_surv >= 0.90 && rem_pace_ok;
		let econ_scale = p.econ_delta * w.w_dollar + p.scale_delta * w.w_scale_tick;
		let safe_econ = if allow_econ_override { econ_scale } else { 0.35 * econ_scale };
		let immediate_extras = safe_econ
			+ p.held_value * w.w_blue_seal * 0.5
			- num::float(p.glass_count) * w.w_glass_break
			- if p.resets_bus { w.w_scale_tick * 4.0 } else { 0.0 }
			- if p.resets_obelisk { w.w_scale_tick * 6.0 } else { 0.0 }
			+ exp_saved_hands * w.w_dollar;
		let prog = (p.mean_score / need.max(1.0)).clamp(0.0, 1.0);
		let rank_u = p_surv * w.v0_clear
			+ p_surv * immediate_extras
			+ 0.20 * prog * w.v0_clear
			+ 0.06 * pace_coverage.min(1.5) * w.v0_clear;
		let ext_u = p_surv * w.v0_clear
			+ p_surv * immediate_extras
			+ 0.10 * prog * w.v0_clear;

		if pi == base_idx {
			base_p_surv = p_surv;
		}
		let cand_extra = econ_scale + p.held_value * w.w_blue_seal * 0.5;
		let base_on_pace = base_mean_ref >= 0.75 * (need / hands_left.max(1.0));
		let clears_next_much_better =
			(!base_on_pace || hands_left <= 2.5) && p_next_1h >= base_next_1h + 0.12;
		let two_hand_base = base_mean_ref + base_mean_next;
		let two_hand_cand = p.mean_score + mean_next;
		let total_much_better = two_hand_cand >= two_hand_base * 1.15
			&& p_surv >= base_p_surv + 0.08
			&& (!base_on_pace || hands_left <= 2.5 || p.mean_score >= base_mean_ref * 0.65);
		let safe_extra_override =
			p_surv >= 0.95 && base_p_surv >= 0.95 && rem_pace_ok && cand_extra > base_extra_ref + 1e-4;
		let much_weaker = pi != base_idx
			&& rem_need > 0.0
			&& p.mean_score < base_mean_ref * 0.75
			&& !(clears_next_much_better && p_surv >= base_p_surv + 0.05)
			&& !total_much_better
			&& !safe_extra_override;

		if pi == base_idx || (!much_weaker && rank_u > best_rank_u + 1e-5) {
			best_p_surv = p_surv;
			best_rank_u = rank_u;
			best_ext_u = ext_u;
			best_idx = pi;
		}
	}

	(best_idx, best_p_surv.max(0.0), best_ext_u)
}

fn eval_quick_best_next(
	future_g: &Game, senv: &ScoreEnv, hand_cards: &[&PlayingCard], need: f64,
) -> (f64, f64) {
	let n = hand_cards.len().min(10);
	if n == 0 {
		return (0.0, 0.0);
	}
	let psychic = future_g.blind.active(BlindKind::Psychic);
	let mut best_exp = 0.0f64;
	let mut best_min = 0.0f64;
	let mut played = Vec::with_capacity(5);
	let mut held = Vec::with_capacity(n);
	let all = (1u32 << n) - 1;
	let mut bits: u32 = 1;
	loop {
		let cnt = bits.count_ones() as usize;
		if cnt > 5 {
			match bits.checked_add(bits & bits.wrapping_neg()) {
				Some(next) if next <= all => {
					bits = next;
					continue;
				}
				_ => break,
			}
		}
		if !(psychic && cnt < 5) {
			played.clear();
			held.clear();
			for (i, &c) in hand_cards.iter().enumerate().take(n) {
				if ((bits >> i) & 1) != 0 {
					played.push(c);
				} else {
					held.push(c);
				}
			}
			let fe = senv.eval_in_game(future_g, &played, &held, false);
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
		if bits == all {
			break;
		}
		bits += 1;
	}
	(best_exp, best_min)
}

#[cfg(test)]
mod tests {
	use super::bucket::{binom, hypergeom_at_least, inclusion_exclusion_all};
	use super::*;
	use crate::Stake;
	use crate::actions::Action;
	use crate::balatro::{BalConfig, BalEnv};
	use crate::card::Forced;
	use crate::data::{Back, BlindKind, Edition, Enhancement, HandType, Joker, Rank, Seal, Suit};
	use crate::inject::Inject;

	fn make_card(id: u32, suit: Suit, rank: Rank) -> PlayingCard {
		PlayingCard::new(id, suit, rank)
	}

	fn add_joker(g: &mut Game, joker: Joker) {
		g.inject(Inject::Joker {
			joker,
			edition: None,
			eternal: false,
		});
	}

	fn default_bal_cfg() -> BalConfig {
		BalConfig {
			back: Back::Red,
			stake: Stake::Gold,
			max_steps: 500,
			reward_blind: 1.0,
			reward_win: 10.0,
			reward_win_log: false,
			endless_ante: 8,
			reward_lose: 0.0,
			reward_lose_partial: false,
			reward_money: false,
			money_per_reward: 15.0,
			reward_best_score: false,
			reward_deckfix: 0.0,
			reward_chips: 0.0,
			reward_blue_seal: 0.0,
			reward_skip_deferred: false,
			step_cost: 0.0,
			toggle_cost: 0.0,
			reorder_mask: true,
			disable_softlocks: true,
			hide_face_down: true,
			record: false,
			auto_cashout: false,
			joker_filters: false,
		}
	}

	fn set_test_hand(g: &mut Game, cards: Vec<PlayingCard>) {
		g.areas.hand.cards = cards;
		g.areas.hand.limit.limit = num::float(g.areas.hand.cards.len().max(8));
	}

	#[test]
	fn exact_hypergeom_flush_and_straight_math() {
		// Standard 47 unseen cards (5 kept, 42 remaining? Say pop=47, 9 Hearts remaining, draw=4).
		let p_flush = hypergeom_at_least(47, 9, 4, 1);
		let exact_flush = 1.0 - binom(38, 4) / binom(47, 4);
		assert!((p_flush - exact_flush).abs() < 1e-12);

		// Two-rank straight draw (say 2-card inside draw needing Ace (4) AND King (4) in 3 draws from 47):
		let p_ie = inclusion_exclusion_all(47, 3, &[4, 4]);
		let exact_both = 1.0 - 2.0 * (binom(43, 3) / binom(47, 3)) + binom(39, 3) / binom(47, 3);
		assert!((p_ie - exact_both).abs() < 1e-12);

		// Verify KnownDeck flush completion matches analytic formula on synthetic 4-heart hand.
		let mut g = Game::new_run("HYP_TEST", Back::Red, Stake::White);
		g.step(Action::SelectBlind).expect("select blind");
		let mut deck = Vec::new();
		for r in [
			Rank::Two,
			Rank::Three,
			Rank::Four,
			Rank::Five,
			Rank::Six,
			Rank::Seven,
			Rank::Eight,
			Rank::Nine,
			Rank::Ten,
		] {
			deck.push(make_card(100 + u32::from(r.id()), Suit::Hearts, r));
		}
		for idx in 0..38u32 {
			deck.push(make_card(200 + idx, Suit::Spades, Rank::Two));
		}
		g.areas.deck = deck;
		let kept = [
			make_card(1, Suit::Hearts, Rank::Ace),
			make_card(2, Suit::Hearts, Rank::King),
			make_card(3, Suit::Hearts, Rank::Queen),
			make_card(4, Suit::Hearts, Rank::Jack),
		];
		let kept_refs: Vec<&PlayingCard> = kept.iter().collect();
		let kd = KnownDeck::from_game(&g, true);
		let probs = kd.hand_completion_probs(&kept_refs, 4, false, false, false);
		assert!(
			(probs[HandType::Flush as usize] - exact_flush).abs() < 1e-12,
			"expected {exact_flush}, got {}",
			probs[HandType::Flush as usize]
		);
	}

	#[test]
	fn zero_peeking_face_down_cards_and_jokers() {
		let make_env = |hidden_deck: Vec<PlayingCard>, hidden_jokers: &[Joker]| -> Game {
			let mut g = Game::new_run("ZP_TEST", Back::Red, Stake::Gold);
			g.step(Action::SelectBlind).expect("select blind");
			g.blind.chips = 150.0;
			g.round.discards_left = 2.0;
			g.round.hands_left = 3.0;
			for &jk in hidden_jokers {
				add_joker(&mut g, jk);
			}
			for j in &mut g.areas.jokers {
				j.core.face_down = true;
			}
			let mut hand = vec![
				make_card(1, Suit::Spades, Rank::Ace),
				make_card(2, Suit::Spades, Rank::King),
				make_card(3, Suit::Hearts, Rank::Nine),
				make_card(4, Suit::Clubs, Rank::Seven),
				make_card(5, Suit::Diamonds, Rank::Four),
			];
			hand[2].core.face_down = true;
			set_test_hand(&mut g, hand);
			g.areas.deck = hidden_deck;
			g
		};

		let mut d1 = Vec::new();
		let mut d2 = Vec::new();
		for r in [Rank::Two, Rank::Three, Rank::Five, Rank::Six, Rank::Ten] {
			d1.push(make_card(10 + u32::from(r.id()), Suit::Spades, r));
			d2.push(make_card(50 + u32::from(r.id()), Suit::Spades, r));
		}
		d2.reverse();

		let g1 = make_env(d1, &[Joker::Blueprint, Joker::Jolly]);
		let mut g2 = make_env(d2, &[Joker::Jolly, Joker::Blueprint]);
		// Swap identity of face-down hand card[2] (same unseen_pool count maintained).
		g2.areas.hand.cards[2].suit = Suit::Clubs;
		g2.areas.hand.cards[2].rank = Rank::Eight;

		let mask = [1u8; N_ACTIONS];
		let dec1 = solve_combat_step(&g1, true, false, &mask, num::id(ACT_PLAY), None);
		let dec2 = solve_combat_step(&g2, true, false, &mask, num::id(ACT_PLAY), None);
		assert!(dec1.is_some());
		let d_a = dec1.expect("decision 1");
		let d_b = dec2.expect("decision 2");
		assert_eq!(d_a.action, d_b.action, "zero-peeking violated on action");
		assert_eq!(d_a.picks, d_b.picks, "zero-peeking violated on picks");
	}

	#[test]
	fn lethal_saves_blue_seal_gold_steel_and_prefers_square_four_cards() {
		let mut g = Game::new_run("LETHAL_ECON", Back::Red, Stake::Gold);
		g.step(Action::SelectBlind).expect("select blind");
		g.blind.chips = 120.0;
		g.hands[HandType::Pair].mult = 5.0; // Make Ace Pair (32 * 5 = 160) cleanly lethal.
		g.round.discards_left = 0.0;
		g.round.hands_left = 3.0;
		add_joker(&mut g, Joker::Square);

		let mut blue_card = make_card(3, Suit::Diamonds, Rank::Two);
		blue_card.seal = Some(Seal::Blue);
		let mut gold_card = make_card(4, Suit::Clubs, Rank::Three);
		gold_card.enhancement = Enhancement::Gold;
		let mut steel_card = make_card(5, Suit::Hearts, Rank::Four);
		steel_card.enhancement = Enhancement::Steel;

		// Pair of Aces (indices 0,1) + junk 5 (6) + junk 7 (7) makes an exact 4-card Pair that saves Blue/Gold/Steel.
		set_test_hand(
			&mut g,
			vec![
				make_card(1, Suit::Spades, Rank::Ace),
				make_card(2, Suit::Hearts, Rank::Ace),
				blue_card,
				gold_card,
				steel_card,
				make_card(6, Suit::Clubs, Rank::Five),
				make_card(7, Suit::Diamonds, Rank::Seven),
			],
		);

		let mut mask = [1u8; N_ACTIONS];
		mask[ACT_DISCARD] = 0;
		let dec = solve_combat_step(&g, true, true, &mask, num::id(ACT_DISCARD), None)
			.expect("should resolve lethal play");
		assert_eq!(dec.kind, OverrideKind::Play);
		let picked: Vec<i32> = dec.picks.into_iter().take_while(|&x| x >= 0).collect();
		assert!(picked.contains(&0) && picked.contains(&1), "must play lethal Ace pair");
		assert!(!picked.contains(&2), "must conserve Blue Seal");
		assert!(!picked.contains(&3), "must conserve Gold Card");
		assert!(!picked.contains(&4), "must conserve Steel Card");
		assert_eq!(picked.len(), 4, "Square Joker should pad lethal Pair to 4 cards");
	}

	#[test]
	fn safe_farm_trading_card_purple_seal_and_mail_when_lethal_locked() {
		let mut g = Game::new_run("SAFE_FARM", Back::Red, Stake::Gold);
		g.step(Action::SelectBlind).expect("select blind");
		g.blind.chips = 300.0;
		g.round.hands_left = 3.0;
		g.round.discards_left = 2.0;
		g.round.discards_used = 0.0;
		g.round.mail_rank.rank = Rank::Two;
		add_joker(&mut g, Joker::Blueprint);
		add_joker(&mut g, Joker::Jolly);
		add_joker(&mut g, Joker::Mail);

		let mut mail_purple = make_card(6, Suit::Diamonds, Rank::Two);
		mail_purple.seal = Some(Seal::Purple);
		// Flush in Spades (indices 0..5) is a locked 1-hand lethal (> 300 chips).
		set_test_hand(
			&mut g,
			vec![
				make_card(1, Suit::Spades, Rank::Ace),
				make_card(2, Suit::Spades, Rank::King),
				make_card(3, Suit::Spades, Rank::Queen),
				make_card(4, Suit::Spades, Rank::Jack),
				make_card(5, Suit::Spades, Rank::Nine),
				mail_purple,
				make_card(7, Suit::Clubs, Rank::Three),
			],
		);

		let mask = [1u8; N_ACTIONS];
		let dec = solve_combat_step(&g, true, false, &mask, num::id(ACT_PLAY), None)
			.expect("should execute utility swap or farm discard");
		assert!(
			dec.kind == OverrideKind::UtilitySwap || dec.kind == OverrideKind::Discard,
			"expected Mail/Purple farm or Blueprint->Mail swap before lethal, got {:?}",
			dec.kind
		);
		if dec.kind == OverrideKind::UtilitySwap {
			assert_eq!(dec.action, num::id(ACT_REORDER_JOKERS));
		} else {
			assert_eq!(dec.action, num::id(ACT_DISCARD));
			assert!(dec.picks.contains(&5), "must discard Mail/Purple card");
		}
	}

	#[test]
	fn cerulean_bell_forced_card_never_illegal_in_step_select() {
		let mut env = BalEnv::new(default_bal_cfg());
		env.reset("CERULEAN_SOLVER");
		let dec_blind = env
			.solve_combat(num::id(ACT_SELECT_BLIND), None);
		let _ = dec_blind;
		let _ = env.step_select(num::id(ACT_SELECT_BLIND), &[]);

		// Construct Cerulean Bell state directly with forced card[0].
		let mut g = env.game().clone();
		g.blind.kind = Some(BlindKind::FinalBell);
		g.blind.disabled = false;
		g.blind.chips = 120.0;
		g.round.hands_left = 2.0;
		g.round.discards_left = 1.0;
		let mut forced_c = make_card(1, Suit::Spades, Rank::Ace);
		forced_c.forced = Forced::Locked { place: 0 };
		set_test_hand(
			&mut g,
			vec![
				forced_c,
				make_card(2, Suit::Hearts, Rank::Ace),
				make_card(3, Suit::Clubs, Rank::Seven),
				make_card(4, Suit::Diamonds, Rank::Four),
				make_card(5, Suit::Hearts, Rank::Nine),
			],
		);
		env.load_game(g, false);
		let dec = env
			.solve_combat(num::id(ACT_PLAY), None)
			.expect("solver returns move on Cerulean Bell");
		let picked_vec: Vec<i32> = dec.picks.into_iter().take_while(|&p| p >= 0).collect();
		assert!(
			!picked_vec.contains(&0),
			"forced card index 0 must NOT appear inside picks"
		);
		let info = env.step_select(dec.action, &picked_vec);
		assert_eq!(info.illegal, 0, "solver action must be 100% legal on Cerulean Bell");
	}

	#[test]
	fn last_hand_no_lethal_discards_for_flush_outs() {
		let mut g = Game::new_run("OUTS_FLUSH", Back::Red, Stake::Gold);
		g.step(Action::SelectBlind).expect("select blind");
		// Target 320 chips: HighCard/Pair (~60 chips) cannot clear, Flush (35+30)*4 = ~260+? Adjust level so Flush=500 >= 320.
		g.hands[HandType::Flush].chips = 80.0;
		g.hands[HandType::Flush].mult = 8.0;
		g.blind.chips = 350.0;
		g.round.hands_left = 1.0;
		g.round.discards_left = 2.0;

		let mut deck = Vec::new();
		for r in [
			Rank::Two,
			Rank::Three,
			Rank::Four,
			Rank::Five,
			Rank::Six,
			Rank::Seven,
			Rank::Eight,
			Rank::Nine,
			Rank::Ten,
		] {
			deck.push(make_card(100 + u32::from(r.id()), Suit::Hearts, r));
		}
		let off_ranks = [
			Rank::Two,
			Rank::Three,
			Rank::Four,
			Rank::Five,
			Rank::Six,
			Rank::Seven,
			Rank::Eight,
			Rank::Nine,
			Rank::Ten,
			Rank::Jack,
		];
		for (idx, &rk) in off_ranks.iter().enumerate() {
			deck.push(make_card(200 + u32::try_from(idx).unwrap_or(0), Suit::Clubs, rk));
			deck.push(make_card(300 + u32::try_from(idx).unwrap_or(0), Suit::Diamonds, rk));
		}
		g.areas.deck = deck;
		set_test_hand(
			&mut g,
			vec![
				make_card(1, Suit::Hearts, Rank::Ace),
				make_card(2, Suit::Hearts, Rank::King),
				make_card(3, Suit::Hearts, Rank::Queen),
				make_card(4, Suit::Hearts, Rank::Jack),
				make_card(5, Suit::Spades, Rank::Two),
				make_card(6, Suit::Clubs, Rank::Three),
				make_card(7, Suit::Diamonds, Rank::Four),
				make_card(8, Suit::Clubs, Rank::Five),
			],
		);

		let mask = [1u8; N_ACTIONS];
		let dec = solve_combat_step(&g, true, true, &mask, num::id(ACT_PLAY), None)
			.expect("should discard junk instead of dying with Pair");
		assert_eq!(dec.action, num::id(ACT_DISCARD));
		let disc: Vec<i32> = dec.picks.into_iter().take_while(|&p| p >= 0).collect();
		assert!(
			disc.contains(&4) && disc.contains(&5) && disc.contains(&6) && disc.contains(&7),
			"must keep 4 Hearts and discard off-suit junk, discarded {disc:?}"
		);
	}

	#[test]
	fn hand1_dna_copies_best_card_when_safe_clear_remains() {
		let mut g = Game::new_run("DNA_SAFE", Back::Red, Stake::Gold);
		g.step(Action::SelectBlind).expect("select blind");
		g.blind.chips = 150.0;
		g.round.hands_left = 3.0;
		g.round.hands_played = 0.0;
		g.round.discards_left = 0.0;
		// Start with [Dna, Blueprint] so Blueprint is idle on the right and must move left of DNA.
		add_joker(&mut g, Joker::Dna);
		add_joker(&mut g, Joker::Blueprint);

		let mut king_poly_red = make_card(1, Suit::Spades, Rank::King);
		king_poly_red.seal = Some(Seal::Red);
		king_poly_red.core.edition = Some(Edition::Polychrome);

		// Remaining 5 Hearts cards (indices 1..6) easily clear 150 via Flush after playing King solo.
		set_test_hand(
			&mut g,
			vec![
				king_poly_red,
				make_card(2, Suit::Hearts, Rank::Ace),
				make_card(3, Suit::Hearts, Rank::Queen),
				make_card(4, Suit::Hearts, Rank::Jack),
				make_card(5, Suit::Hearts, Rank::Nine),
				make_card(6, Suit::Hearts, Rank::Eight),
			],
		);

		let mask = [1u8; N_ACTIONS];
		// First check Blueprint swaps onto DNA, then after reorder plays index 0 solo!
		let dec1 = solve_combat_step(&g, true, false, &mask, num::id(ACT_PLAY), None)
			.expect("should reorder Blueprint->DNA");
		assert_eq!(dec1.action, num::id(ACT_REORDER_JOKERS));

		// Even with jokers_reordered=false, once ordered [Blueprint, Dna], must play solo King directly.
		g.areas.jokers.swap(0, 1);
		let dec_ready = solve_combat_step(&g, true, false, &mask, num::id(ACT_PLAY), None)
			.expect("should play solo Red Seal Polychrome King once Blueprint already copies DNA");
		assert_eq!(dec_ready.action, num::id(ACT_PLAY));

		let dec2 = solve_combat_step(&g, true, true, &mask, num::id(ACT_PLAY), None)
			.expect("should play solo Red Seal Polychrome King for DNA");
		let picked: Vec<i32> = dec2.picks.into_iter().take_while(|&p| p >= 0).collect();
		assert_eq!(picked, vec![0], "DNA should copy Red Seal Polychrome King solo");
	}

	#[test]
	fn blind_select_utility_swap_guards_ceremonial_dagger() {
		let mut g = Game::new_run("DAGGER_GUARD", Back::Red, Stake::Gold);
		add_joker(&mut g, Joker::Blueprint);
		add_joker(&mut g, Joker::Ceremonial);
		add_joker(&mut g, Joker::Burglar);

		let mask = [1u8; N_ACTIONS];
		let dec = solve_combat_step(&g, true, false, &mask, num::id(ACT_SELECT_BLIND), None)
			.expect("should swap Blueprint onto Burglar safely");
		assert_eq!(dec.action, num::id(ACT_REORDER_JOKERS));
		let mut scratch = g.clone();
		play::apply_joker_picks_in_scratch(&mut scratch, &dec.picks);
		let dag_pos = scratch
			.areas
			.jokers
			.iter()
			.position(|j| j.is_joker(Joker::Ceremonial))
			.expect("dagger present");
		if dag_pos + 1 < scratch.areas.jokers.len() {
			assert!(
				!scratch.areas.jokers[dag_pos + 1].is_joker(Joker::Blueprint),
				"Ceremonial Dagger must never sit immediately left of Blueprint"
			);
		}
	}

	#[test]
	fn strong_full_house_beats_speculative_discard_and_three_of_a_kind() {
		let mut g = Game::new_run("FH_VS_DISC", Back::Red, Stake::Gold);
		g.flow.phase = Phase::Round;
		g.flow.state = State::SelectingHand;
		g.blind.chips = 450.0;
		g.round.chips = 0.0;
		g.round.hands_left = 4.0;
		g.round.discards_left = 1.0;
		// Hand: three Queens (FullHouse w/ two Jacks = 348 < 450) + non-matching junk.
		g.areas.hand.cards = vec![
			PlayingCard::new(101, Suit::Spades, Rank::Queen),
			PlayingCard::new(102, Suit::Hearts, Rank::Queen),
			PlayingCard::new(103, Suit::Diamonds, Rank::Queen),
			PlayingCard::new(104, Suit::Clubs, Rank::Two),
			PlayingCard::new(105, Suit::Spades, Rank::Four),
			PlayingCard::new(106, Suit::Hearts, Rank::Jack),
			PlayingCard::new(107, Suit::Clubs, Rank::Jack),
			PlayingCard::new(108, Suit::Diamonds, Rank::Seven),
		];
		let mask = [1u8; N_ACTIONS];
		let dec_d1 = solve_combat_step(&g, true, false, &mask, num::id(ACT_DISCARD), None)
			.expect("should prefer playing strong 2-hand FullHouse over speculative discard");
		assert_ne!(dec_d1.action, num::id(ACT_DISCARD), "must not burn discard vs guaranteed 2-hand FullHouse");
		let picked1: Vec<i32> = dec_d1.picks.into_iter().take_while(|&p| p >= 0).collect();
		assert_eq!(picked1.len(), 5, "should play FullHouse [Q,Q,Q,J,J], not 3oaK");

		g.round.discards_left = 0.0;
		let dec_d0 = solve_combat_step(&g, true, false, &mask, num::id(ACT_PLAY), None)
			.expect("should choose FullHouse over weaker 3oaK");
		let picked0: Vec<i32> = dec_d0.picks.into_iter().take_while(|&p| p >= 0).collect();
		assert_eq!(picked0.len(), 5, "should pick 5-card FullHouse over 3oaK kickers");
	}

	#[test]
	fn no_bogus_reorder_for_commutative_jokers_with_lucky_cards() {
		let mut g = Game::new_run("NO_FAKE_REORDER", Back::Red, Stake::Gold);
		g.flow.phase = Phase::Round;
		g.flow.state = State::SelectingHand;
		g.blind.chips = 500_000.0;
		g.round.chips = 0.0;
		g.round.hands_left = 3.0;
		g.round.discards_left = 0.0;
		// Commutative pair: IceCream (+Chips) + Blackboard (x3 Mult), plus Lucky Ace in hand.
		add_joker(&mut g, Joker::IceCream);
		add_joker(&mut g, Joker::Blackboard);
		let mut lucky_ace = PlayingCard::new(201, Suit::Clubs, Rank::Ace);
		lucky_ace.enhancement = Enhancement::Lucky;
		g.areas.hand.cards = vec![
			PlayingCard::new(200, Suit::Spades, Rank::Ace),
			lucky_ace,
			PlayingCard::new(202, Suit::Spades, Rank::Ten),
			PlayingCard::new(203, Suit::Clubs, Rank::Ten),
			PlayingCard::new(204, Suit::Spades, Rank::Six),
		];
		let mask = [1u8; N_ACTIONS];
		let dec = solve_combat_step(&g, true, false, &mask, num::id(ACT_PLAY), None)
			.expect("should return play directly");
		assert_ne!(
			dec.action,
			num::id(ACT_REORDER_JOKERS),
			"commutative +Chips and xMult must never emit a fake CombatReorder"
		);
	}

	#[test]
	fn blue_seal_conserved_on_lethal_even_when_cons_full() {
		let mut g = Game::new_run("BLUE_CONS_FULL", Back::Red, Stake::Gold);
		g.flow.phase = Phase::Round;
		g.flow.state = State::SelectingHand;
		g.blind.chips = 150.0;
		g.round.chips = 0.0;
		g.round.hands_left = 4.0;
		g.round.discards_left = 0.0;
		add_joker(&mut g, Joker::Joker); // +4 Mult so two Aces or Flush easily clears.
		// Fill consumable slots (2/2) so cons_room == false.
		let p1 = crate::card::make_card(
			&mut g,
			crate::card::Kind::Planet(crate::data::Planet::Mercury),
		);
		g.areas.consumables.push(p1);
		let p2 = crate::card::make_card(
			&mut g,
			crate::card::Kind::Planet(crate::data::Planet::Venus),
		);
		g.areas.consumables.push(p2);
		// Two Clubs Flushes available, or two Pairs; card 0 is Blue Seal Ace of Clubs!
		let mut c0 = PlayingCard::new(300, Suit::Clubs, Rank::Ace);
		c0.seal = Some(crate::data::Seal::Blue);
		g.areas.hand.cards = vec![
			c0,
			PlayingCard::new(301, Suit::Clubs, Rank::King),
			PlayingCard::new(302, Suit::Clubs, Rank::Queen),
			PlayingCard::new(303, Suit::Clubs, Rank::Jack),
			PlayingCard::new(304, Suit::Clubs, Rank::Ten),
			PlayingCard::new(305, Suit::Clubs, Rank::Nine),
			PlayingCard::new(306, Suit::Hearts, Rank::Two),
		];
		let mask = [1u8; N_ACTIONS];
		let dec = solve_combat_step(&g, true, false, &mask, num::id(ACT_PLAY), None)
			.expect("should play lethal Flush holding Blue Seal");
		let picked: Vec<i32> = dec.picks.into_iter().take_while(|&p| p >= 0).collect();
		assert!(
			!picked.contains(&0),
			"must conserve Blue Seal card (index 0) on lethal play even when consumables are full, picked={picked:?}"
		);
	}

	#[test]
	fn policy_guarded_preserves_multi_hand_and_fixes_last_hand_lethal_and_discards() {
		let mut g = Game::new_run("E15_GUARD", Back::Red, Stake::Gold);
		g.flow.phase = Phase::Round;
		g.flow.state = State::SelectingHand;
		g.run.ante = 4; // Late ante: multi-hand farm plays and late discards stay under policy control.
		g.blind.chips = 150.0;
		g.round.chips = 0.0;
		g.round.hands_left = 3.0;
		g.round.discards_left = 2.0;
		add_joker(&mut g, Joker::Joker); // +4 Mult -> Flush easily clears 150.
		g.areas.hand.cards = vec![
			PlayingCard::new(400, Suit::Spades, Rank::Ace),
			PlayingCard::new(401, Suit::Spades, Rank::King),
			PlayingCard::new(402, Suit::Spades, Rank::Ten),
			PlayingCard::new(403, Suit::Spades, Rank::Seven),
			PlayingCard::new(404, Suit::Spades, Rank::Four),
			PlayingCard::new(405, Suit::Hearts, Rank::Two),
			PlayingCard::new(406, Suit::Diamonds, Rank::Three),
		];
		let mask = [1u8; N_ACTIONS];
		let pol_picks = [5, -1, -1, -1, -1]; // Policy intentionally farms High Card 2 of Hearts on hands_left=3.
		assert!(
			solve_combat_step_with_picks(&g, true, false, &mask, num::id(ACT_PLAY), Some(pol_picks), false, None).is_none(),
			"multi-hand guarded mode must preserve policy's intentional non-lethal h>=2 play"
		);

		// Same hand on last hand (`hands_left = 1`): must catch missed lethal and override to Spades Flush!
		g.round.hands_left = 1.0;
		let dec = solve_combat_step_with_picks(&g, true, false, &mask, num::id(ACT_PLAY), Some(pol_picks), false, None)
			.expect("last-hand guard must rescue missed 1-hand lethal");
		assert_eq!(dec.kind, OverrideKind::Play);
		let flush_act = ACT_PLAY_HAND + HandType::ALL.iter().position(|&h| h == HandType::Flush).unwrap();
		assert_eq!(dec.action, num::id(flush_act));

		// On Ante 1 non-lethal discard, guarded mode upgrades a weak discard keeping four Hearts!
		g.run.ante = 1;
		g.blind.chips = 10_000.0; // No 1-hand lethal available
		g.round.hands_left = 3.0;
		g.areas.hand.cards = vec![
			PlayingCard::new(410, Suit::Hearts, Rank::Ace),
			PlayingCard::new(411, Suit::Hearts, Rank::King),
			PlayingCard::new(412, Suit::Hearts, Rank::Queen),
			PlayingCard::new(413, Suit::Hearts, Rank::Ten),
			PlayingCard::new(414, Suit::Clubs, Rank::Three),
			PlayingCard::new(415, Suit::Spades, Rank::Four),
			PlayingCard::new(416, Suit::Diamonds, Rank::Five),
		];
		let bad_disc = [0, 1, -1, -1, -1]; // Brokenly discarding Hearts Ace & King!
		let dc = solve_combat_step_with_picks(&g, true, false, &mask, num::id(ACT_DISCARD), Some(bad_disc), false, None)
			.expect("Ante 1 guarded mode should refine broken discard");
		assert_eq!(dc.action, num::id(ACT_DISCARD));
		let dp: Vec<i32> = dc.picks.into_iter().take_while(|&p| p >= 0).collect();
		assert!(!dp.contains(&0) && !dp.contains(&1), "refined discard must keep Hearts, got {dp:?}");
	}

	#[test]
	fn policy_guarded_triggers_hand1_dna_and_trading_card_disc1() {
		let mut g = Game::new_run("E15_DNA_TC", Back::Red, Stake::Gold);
		g.flow.phase = Phase::Round;
		g.flow.state = State::SelectingHand;
		g.run.ante = 5;
		g.blind.chips = 600.0;
		g.round.chips = 0.0;
		g.round.hands_left = 4.0;
		g.round.hands_played = 0.0;
		g.round.discards_left = 2.0;
		g.round.discards_used = 0.0;
		add_joker(&mut g, Joker::Dna);
		add_joker(&mut g, Joker::Trading);
		add_joker(&mut g, Joker::Joker);
		let mut c0 = PlayingCard::new(420, Suit::Spades, Rank::King);
		c0.enhancement = Enhancement::Steel;
		c0.seal = Some(crate::data::Seal::Red);
		g.areas.hand.cards = vec![
			c0,
			PlayingCard::new(421, Suit::Hearts, Rank::Ace),
			PlayingCard::new(422, Suit::Hearts, Rank::King),
			PlayingCard::new(423, Suit::Hearts, Rank::Queen),
			PlayingCard::new(424, Suit::Hearts, Rank::Jack),
			PlayingCard::new(425, Suit::Hearts, Rank::Ten),
			PlayingCard::new(426, Suit::Clubs, Rank::Two),
			PlayingCard::new(427, Suit::Diamonds, Rank::Three),
		];
		let mask = [1u8; N_ACTIONS];
		let pol_flush = [1, 2, 3, 4, 5]; // Policy wants to slam lethal Flush without DNA copy!
		let dna_dec = solve_combat_step_with_picks(&g, true, false, &mask, num::id(ACT_PLAY), Some(pol_flush), false, None)
			.expect("guarded mode must trigger Hand-1 DNA solo copy");
		assert_eq!(dna_dec.action, num::id(ACT_PLAY));
		assert_eq!(dna_dec.picks, [0, -1, -1, -1, -1]);

		// Now advance past Hand 1 (DNA no longer eligible), raise chips target so no 1-hand lethal, check Trading Card Disc 1.
		g.round.hands_played = 1.0;
		g.blind.chips = 1_000_000.0;
		let pol_multi_disc = [6, 7, -1, -1, -1]; // Policy tries 2-card discard on Discard 1 -> Trading Card prefers 1-card discard!
		let tc_dec = solve_combat_step_with_picks(&g, true, false, &mask, num::id(ACT_DISCARD), Some(pol_multi_disc), false, None)
			.expect("guarded mode must refine Discard-1 to single card for Trading Card");
		assert_eq!(tc_dec.action, num::id(ACT_DISCARD));
		let dp: Vec<i32> = tc_dec.picks.into_iter().take_while(|&p| p >= 0).collect();
		assert_eq!(dp.len(), 1, "Trading Card Discard 1 must discard exactly 1 card, got {dp:?}");
	}

	#[test]
	fn custom_combat_econ_weights_steer_choices_and_sanitize_inputs() {
		let mut g = Game::new_run("E2_WEIGHTS", Back::Red, Stake::Gold);
		g.flow.phase = Phase::Round;
		g.flow.state = State::SelectingHand;
		g.run.ante = 4;
		g.blind.chips = 150.0;
		g.round.chips = 0.0;
		g.round.hands_left = 3.0;
		g.round.discards_left = 2.0;
		add_joker(&mut g, Joker::Joker);

		// Sanitization: NaN preserves game default, huge values clamp safely.
		let base_w = CombatEconWeights::from_game(&g);
		let custom_san = CombatEconWeights::from_game_with_slice(
			&g,
			&[f64::NAN, 9.0, -5.0, 0.08, f64::INFINITY, 10.0],
		);
		assert!((custom_san.v0_clear - base_w.v0_clear).abs() < 1e-12);
		assert!((custom_san.w_dollar - 0.15).abs() < 1e-12);
		assert!(custom_san.w_blue_seal.abs() < 1e-12);
		assert!((custom_san.w_purple_seal - 0.08).abs() < 1e-12);
		assert!((custom_san.w_scale_tick - base_w.w_scale_tick).abs() < 1e-12);
		assert!((custom_san.safety_delta_p - 0.25).abs() < 1e-12);

		// Two disjoint Spades Flushes exist, OR 1 lethal Flush plus 1 non-scoring Purple Seal club.
		let mut purple = PlayingCard::new(506, Suit::Clubs, Rank::Three);
		purple.seal = Some(crate::data::Seal::Purple);
		g.areas.hand.cards = vec![
			PlayingCard::new(500, Suit::Spades, Rank::Ace),
			PlayingCard::new(501, Suit::Spades, Rank::King),
			PlayingCard::new(502, Suit::Spades, Rank::Queen),
			PlayingCard::new(503, Suit::Spades, Rank::Nine),
			PlayingCard::new(504, Suit::Spades, Rank::Four),
			PlayingCard::new(505, Suit::Spades, Rank::Seven),
			purple,
		];
		let mask = [1u8; N_ACTIONS];
		// With w_purple_seal = 0.0, farm discard gains nothing -> immediately plays lethal Flush.
		let w_zero = CombatEconWeights::from_game_with_slice(&g, &[0.7, 0.0, 0.0, 0.0, 0.0, 0.008]);
		let dec_no_farm = solve_combat_step(&g, true, false, &mask, num::id(ACT_PLAY), Some(w_zero))
			.expect("lethal play expected when farm weights are zero");
		assert_eq!(dec_no_farm.kind, OverrideKind::Play);

		// With strong w_purple_seal = 0.09 (6th Spade guarantees lethal even if redraw whiffs!), solver farms Purple Seal!
		let w_purple = CombatEconWeights::from_game_with_slice(&g, &[0.7, 0.01, 0.02, 0.09, 0.01, 0.008]);
		let dec_farm = solve_combat_step(&g, true, false, &mask, num::id(ACT_PLAY), Some(w_purple))
			.expect("farm discard expected when w_purple_seal is high and lethal remains");
		assert_eq!(dec_farm.kind, OverrideKind::Discard);
		assert_eq!(dec_farm.picks, [6, -1, -1, -1, -1]);
	}

	#[test]
	fn full_combat_rejects_todo_list_bait_when_behind_pace() {
		let mut g = Game::new_run("E2_TODOLIST_BAIT", Back::Red, Stake::Gold);
		g.step(Action::SelectBlind).expect("select blind");
		g.blind.chips = 600.0;
		g.round.chips = 0.0;
		g.round.hands_left = 7.0;
		g.round.discards_left = 0.0;
		add_joker(&mut g, Joker::Burglar);
		add_joker(&mut g, Joker::TodoList);
		g.areas.jokers[1].ab.to_do = Some(HandType::HighCard);

		g.areas.hand.cards = vec![
			PlayingCard::new(600, Suit::Hearts, Rank::Ace),
			PlayingCard::new(601, Suit::Clubs, Rank::Ace),
			PlayingCard::new(602, Suit::Spades, Rank::King),
			PlayingCard::new(603, Suit::Diamonds, Rank::King),
			PlayingCard::new(604, Suit::Hearts, Rank::Two),
			PlayingCard::new(605, Suit::Clubs, Rank::Four),
			PlayingCard::new(606, Suit::Diamonds, Rank::Seven),
			PlayingCard::new(607, Suit::Spades, Rank::Nine),
		];
		let mask = [1u8; N_ACTIONS];
		let hc_act = num::id(ACT_PLAY_HAND + HandType::ALL.iter().position(|&h| h == HandType::HighCard).unwrap());
		let pair_act = num::id(ACT_PLAY_HAND + HandType::ALL.iter().position(|&h| h == HandType::Pair).unwrap());
		let tp_act = num::id(ACT_PLAY_HAND + HandType::ALL.iter().position(|&h| h == HandType::TwoPair).unwrap());

		// Behind pace (need=600, hl=7): must play Pair/TwoPair (NOT throw High Card for Todo List bait!).
		let dec_pace = solve_combat_step(&g, true, false, &mask, num::id(ACT_PLAY), None)
			.expect("should play real scoring/cycling pair instead of throwing Todo List High Card");
		assert_eq!(dec_pace.kind, OverrideKind::Play);
		assert_ne!(
			dec_pace.action,
			num::id(ACT_PLAY),
			"must not throw weak High Card for Todo List when behind pace"
		);
		assert!(
			dec_pace.action == tp_act || dec_pace.action == pair_act,
			"expected TwoPair ({tp_act}) or Pair ({pair_act}), got {}",
			dec_pace.action
		);

		// Tight 2-hand race (need=160, hl=2, TwoPair=124 leaves 36): must play TwoPair cleanly over Todo List & over splitting pairs.
		g.blind.chips = 160.0;
		g.round.hands_left = 2.0;
		let dec_tight = solve_combat_step(&g, true, false, &mask, num::id(ACT_PLAY), None)
			.expect("should play Two Pair on tight 2-hand pace");
		assert_eq!(dec_tight.kind, OverrideKind::Play);
		assert_eq!(dec_tight.action, tp_act);

		// When massively ahead on pace (need=100, hl=5, Pair=64 vs High Card=16), farming Todo List IS safe!
		g.blind.chips = 100.0;
		g.round.hands_left = 5.0;
		g.areas.hand.cards[2].rank = Rank::Queen;
		g.areas.hand.cards[3].rank = Rank::Jack;
		let dec_safe = solve_combat_step(&g, true, false, &mask, num::id(ACT_PLAY), None)
			.expect("should play when need=100 hl=5");
		assert_eq!(dec_safe.kind, OverrideKind::Play);
		assert_eq!(dec_safe.action, num::id(ACT_PLAY), "HighCard encodes as ACT_PLAY=0");
		let picked: Vec<usize> = dec_safe
			.picks
			.into_iter()
			.take_while(|&p| p >= 0)
			.map(|p| usize::try_from(p).unwrap())
			.collect();
		assert!(
			!(picked.contains(&0) && picked.contains(&1)),
			"expected HighCard Todo List farm when ahead on pace rather than Pair of Aces, picked={picked:?}"
		);
		let _ = hc_act;
	}

	#[test]
	fn full_combat_anaglyph_plays_paced_two_pair_over_weak_high_card_draw() {
		let mut g = Game::new_run("E2_ANAGLYPH_PACE", Back::Anaglyph, Stake::Gold);
		g.step(Action::SelectBlind).expect("select blind");
		g.blind.chips = 500.0;
		g.round.chips = 0.0;
		g.round.hands_left = 2.0;
		g.round.discards_left = 0.0;
		add_joker(&mut g, Joker::Joker); // +4 Mult: Two Pair (A,A,K,K) = 372, High Card <= 80.

		g.areas.hand.cards = vec![
			PlayingCard::new(700, Suit::Spades, Rank::Ace),
			PlayingCard::new(701, Suit::Hearts, Rank::Ace),
			PlayingCard::new(702, Suit::Spades, Rank::King),
			PlayingCard::new(703, Suit::Diamonds, Rank::King),
			PlayingCard::new(704, Suit::Spades, Rank::Nine),
			PlayingCard::new(705, Suit::Clubs, Rank::Four),
			PlayingCard::new(706, Suit::Diamonds, Rank::Six),
			PlayingCard::new(707, Suit::Hearts, Rank::Eight),
		];
		let mask = [1u8; N_ACTIONS];
		let tp_act = num::id(ACT_PLAY_HAND + HandType::ALL.iter().position(|&h| h == HandType::TwoPair).unwrap());
		let dec = solve_combat_step(&g, true, false, &mask, num::id(ACT_PLAY), None)
			.expect("should play paced Two Pair on 2 hands left");
		assert_eq!(dec.kind, OverrideKind::Play);
		assert_eq!(dec.action, tp_act, "must play Two Pair (372 chips) over High Card Flush-bait");
	}

	#[test]
	fn full_combat_does_not_split_made_pair_for_gutshot_discard() {
		let mut g = Game::new_run("E2_PAIR_SPLIT", Back::Blue, Stake::Gold);
		g.step(Action::SelectBlind).expect("select blind");
		g.blind.chips = 600.0;
		g.round.chips = 0.0;
		g.round.hands_left = 5.0;
		g.round.discards_left = 2.0;

		g.areas.hand.cards = vec![
			PlayingCard::new(800, Suit::Clubs, Rank::Ace),
			PlayingCard::new(801, Suit::Clubs, Rank::Queen),
			PlayingCard::new(802, Suit::Clubs, Rank::Seven),
			PlayingCard::new(803, Suit::Hearts, Rank::Six),
			PlayingCard::new(804, Suit::Spades, Rank::Five),
			PlayingCard::new(805, Suit::Hearts, Rank::Five),
			PlayingCard::new(806, Suit::Spades, Rank::Three),
		];
		let mask = [1u8; N_ACTIONS];
		let dec = solve_combat_step(&g, true, false, &mask, num::id(ACT_DISCARD), None)
			.expect("should return discard decision");
		assert_eq!(dec.kind, OverrideKind::Discard);
		let disc_5s = usize::from(dec.picks.contains(&4)) + usize::from(dec.picks.contains(&5));
		assert_ne!(
			disc_5s, 1,
			"must not split made Pair of 5s for a 4-out gutshot: picks={:?}",
			dec.picks
		);
	}

	#[test]
	fn full_combat_plays_on_pace_two_pair_over_weak_pair() {
		let mut g = Game::new_run("E2_GHOST_TWO_PAIR", Back::Ghost, Stake::Gold);
		g.step(Action::SelectBlind).expect("select blind");
		g.blind.chips = 300.0;
		g.round.chips = 0.0;
		g.round.hands_left = 4.0;
		g.round.discards_left = 0.0;

		g.areas.hand.cards = vec![
			PlayingCard::new(810, Suit::Clubs, Rank::Ace),
			PlayingCard::new(811, Suit::Diamonds, Rank::Ace),
			PlayingCard::new(812, Suit::Diamonds, Rank::King),
			PlayingCard::new(813, Suit::Diamonds, Rank::Eight),
			PlayingCard::new(814, Suit::Clubs, Rank::Seven),
			PlayingCard::new(815, Suit::Spades, Rank::Four),
			PlayingCard::new(816, Suit::Clubs, Rank::Three),
			PlayingCard::new(817, Suit::Diamonds, Rank::Three),
		];
		let mask = [1u8; N_ACTIONS];
		let tp_act = num::id(ACT_PLAY_HAND + HandType::ALL.iter().position(|&h| h == HandType::TwoPair).unwrap());
		let dec = solve_combat_step(&g, true, false, &mask, num::id(ACT_PLAY), None)
			.expect("should play on-pace Two Pair");
		assert_eq!(dec.kind, OverrideKind::Play);
		assert_eq!(
			dec.action, tp_act,
			"must play on-pace Two Pair AA33 over dumping 2/3 of score for Pair of 3s"
		);
	}

	#[test]
	fn full_combat_plays_made_flush_over_speculative_discard() {
		let mut g = Game::new_run("E2_MADE_FLUSH", Back::Painted, Stake::Gold);
		g.flow.phase = Phase::Round;
		g.flow.state = State::SelectingHand;
		g.blind.chips = 600.0;
		g.round.chips = 0.0;
		g.round.hands_left = 4.0;
		g.round.discards_left = 2.0;

		g.areas.hand.cards = vec![
			PlayingCard::new(820, Suit::Hearts, Rank::Ace),
			PlayingCard::new(821, Suit::Clubs, Rank::Queen),
			PlayingCard::new(822, Suit::Clubs, Rank::Jack),
			PlayingCard::new(823, Suit::Hearts, Rank::Nine),
			PlayingCard::new(824, Suit::Hearts, Rank::Eight),
			PlayingCard::new(825, Suit::Clubs, Rank::Seven),
			PlayingCard::new(826, Suit::Spades, Rank::Six),
			PlayingCard::new(827, Suit::Hearts, Rank::Five),
			PlayingCard::new(828, Suit::Diamonds, Rank::Five),
			PlayingCard::new(829, Suit::Hearts, Rank::Four),
		];
		let mask = [1u8; N_ACTIONS];
		let fl_act = num::id(ACT_PLAY_HAND + HandType::ALL.iter().position(|&h| h == HandType::Flush).unwrap());
		let dec = solve_combat_step(&g, true, false, &mask, fl_act, None)
			.expect("should play made 296-pt Flush instead of burning discard");
		assert_eq!(dec.kind, OverrideKind::Play);
		assert_eq!(dec.action, fl_act, "must play made Flush over speculative discard");
	}

	#[test]
	fn full_combat_needle_with_business_card_discards_instead_of_0pct_suicide() {
		let mut g = Game::new_run("E2_NEEDLE_BIZ", Back::Zodiac, Stake::Gold);
		g.flow.phase = Phase::Round;
		g.flow.state = State::SelectingHand;
		g.blind.chips = 3200.0;
		g.round.chips = 0.0;
		g.round.hands_left = 1.0;
		g.round.discards_left = 2.0;
		add_joker(&mut g, Joker::Business);
		add_joker(&mut g, Joker::Selzer);
		add_joker(&mut g, Joker::Ramen);
		add_joker(&mut g, Joker::MysticSummit);

		g.areas.hand.cards = vec![
			PlayingCard::new(830, Suit::Spades, Rank::King),
			PlayingCard::new(831, Suit::Hearts, Rank::Jack),
			PlayingCard::new(832, Suit::Diamonds, Rank::Jack),
			PlayingCard::new(833, Suit::Spades, Rank::Ten),
			PlayingCard::new(834, Suit::Clubs, Rank::Six),
			PlayingCard::new(835, Suit::Hearts, Rank::Five),
			PlayingCard::new(836, Suit::Diamonds, Rank::Three),
			PlayingCard::new(837, Suit::Spades, Rank::Two),
		];
		let mask = [1u8; N_ACTIONS];
		let dec = solve_combat_step(&g, true, false, &mask, num::id(ACT_DISCARD), None)
			.expect("should discard with 2 discards left rather than 0% score suicide");
		assert_eq!(
			dec.kind,
			OverrideKind::Discard,
			"must not suicide 0%-clear Pair of Jacks under Business Card on The Needle"
		);
	}
}
