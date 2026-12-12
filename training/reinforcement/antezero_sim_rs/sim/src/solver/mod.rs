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
		return Some(finalize_play(g, &senv, &best_play, need, hide_face_down, mask, can_reorder));
	}

	solve_regime_b(
		g,
		&senv,
		&kd,
		&plays,
		best_play,
		mask,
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
	mask: &[u8; N_ACTIONS], jokers_reordered: bool, can_reorder: bool, hide_face_down: bool,
	w: &CombatEconWeights,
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
				dc.p_clear_1hand > 0.0 || dc.expected_best_score > best_play.mean_score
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
		let has_green = !senv.has_hidden_joker
			&& g.areas.jokers.iter().any(|j| !j.core.debuff && j.is_joker(Joker::GreenJoker));
		let per_hand_pace = need / hands_left.max(1.0);
		let weak_pace_discard = best_play.mean_score < 0.50 * per_hand_pace
			&& dc.expected_best_score >= (best_play.mean_score * 1.35).max(best_play.mean_score + 20.0)
			&& !has_green;
		let tol = if weak_pace_discard { 0.12 } else { w.safety_delta_p };
		let safety_violation = dc.p_clear_multi + tol < play_multi_p;
		if !safety_violation && (weak_pace_discard || dc.j_combat > play_multi_u + 1e-4) {
			return Some(finalize_discard(g, hide_face_down, jokers_reordered, can_reorder, dc.mask));
		}
		if dc.p_clear_multi > play_multi_p + 0.03 {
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
	let want_disc_refine =
		pol_is_disc && discards_left > 0.0 && mask[ACT_DISCARD] != 0 && (g.run.ante <= 2 || has_trading_disc1);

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
		if g.run.ante <= 2 && !has_1hand_lethal && !plays.is_empty() {
			let (best_play, _) =
				select_lethal_aligned_play(&plays, &w, policy_action, hands_left, need);
			if let Some(dec) = solve_regime_b(
				g,
				&senv,
				&kd,
				&plays,
				best_play,
				mask,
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

	// Select up to 10 diverse candidates: top shortest + max-cycle (up to 5-card) per distinct (HandType, score).
	let mut cand_indices: Vec<usize> = Vec::with_capacity(10);
	for (pi, p) in plays.iter().enumerate() {
		if cand_indices.len() >= 10 {
			break;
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
	let n_samples = 10usize;
	let shared_draws = kd.sample_crn_draws(max_draw, n_samples, seed_base);

	let mut best_idx = 0usize;
	let mut best_p_surv = -1.0f64;
	let mut best_u = f64::NEG_INFINITY;
	let mut senv_next = senv.clone();
	senv_next.hands_left_now = rem_h;

	let base_mean_ref = plays[0].mean_score;
	let base_extra_ref = plays[0].econ_delta * w.w_dollar
		+ plays[0].scale_delta * w.w_scale_tick
		+ plays[0].held_value * w.w_blue_seal * 0.5;
	let mut base_p_surv = 0.0f64;

	for &pi in &cand_indices {
		let p = &plays[pi];
		let rem_need = (need - p.mean_score).max(0.0);
		if rem_need <= 0.0 {
			let u = p.combat_utility(w, hands_left, need);
			if 1.0 > best_p_surv || (best_p_surv >= 1.0 && u > best_u) {
				best_p_surv = 1.0;
				best_u = u;
				best_idx = pi;
			}
			if pi == 0 {
				base_p_surv = 1.0;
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
		let p_surv = multi_hand_survival(p_next_1h, mean_next, rem_need, rem_h, discards_left);

		// Apples-to-apples expected remaining hands using identical 0.65 subsequent-hand decay.
		let extra_after_miss = if rem_need <= mean_next {
			1.0
		} else {
			1.0 + ((rem_need - mean_next) / (0.65 * mean_next).max(1.0)).clamp(0.0, (rem_h - 1.0).max(0.0))
		};
		let exp_saved_hands =
			((hands_left - 2.0).max(0.0) * p_next_1h + (hands_left - 1.0 - extra_after_miss).max(0.0) * (1.0 - p_next_1h))
				.max(0.0);

		let immediate_extras = p.econ_delta * w.w_dollar
			+ p.held_value * w.w_blue_seal * 0.5
			+ p.scale_delta * w.w_scale_tick
			- num::float(p.glass_count) * w.w_glass_break
			- if p.resets_bus { w.w_scale_tick * 4.0 } else { 0.0 }
			- if p.resets_obelisk { w.w_scale_tick * 6.0 } else { 0.0 }
			+ exp_saved_hands * w.w_dollar;
		let u = p_surv * w.v0_clear
			+ p_surv * immediate_extras
			+ 0.10 * (p.mean_score / need.max(1.0)).clamp(0.0, 1.0) * w.v0_clear;

		if pi == 0 {
			base_p_surv = p_surv;
		}
		let cand_extra = p.econ_delta * w.w_dollar
			+ p.scale_delta * w.w_scale_tick
			+ p.held_value * w.w_blue_seal * 0.5;
		// Never sacrifice a strong paced hand (>= 75% per-hand pace) for a much weaker Pair/HighCard
		// off 10-sample CRN variance; only allow big sacrifices when desperate or hugely higher survival.
		let base_on_pace = base_mean_ref >= 0.75 * (need / hands_left.max(1.0));
		let req_dp = if base_on_pace { 0.14 } else { 0.09 };
		let much_weaker = pi > 0
			&& p.mean_score < base_mean_ref * 0.70
			&& cand_extra <= base_extra_ref + 1e-4
			&& p_surv <= base_p_surv + req_dp;

		if (best_idx == 0 && best_p_surv < 0.0) || (!much_weaker && u > best_u + 1e-5) {
			best_p_surv = p_surv;
			best_u = u;
			best_idx = pi;
		}
	}

	(best_idx, best_p_surv.max(0.0), best_u)
}

fn eval_quick_best_next(
	future_g: &Game, senv: &ScoreEnv, hand_cards: &[&PlayingCard], need: f64,
) -> (f64, f64) {
	let n = hand_cards.len().min(9);
	if n == 0 {
		return (0.0, 0.0);
	}
	let psychic = future_g.blind.active(BlindKind::Psychic);
	let mut best_exp = 0.0f64;
	let mut best_min = 0.0f64;
	let mut played = Vec::with_capacity(5);
	let mut held = Vec::with_capacity(n);
	let step = if n <= 8 { 1 } else { 2 };
	for bits in (1usize..(1usize << n)).step_by(step) {
		let cnt = bits.count_ones() as usize;
		if cnt == 0 || cnt > 5 || (psychic && cnt < 5) {
			continue;
		}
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
		if fe.debuffed_hand {
			continue;
		}
		if fe.min_score >= need && need > 0.0 {
			return (fe.expected_score.max(best_exp), fe.min_score);
		}
		if fe.expected_score > best_exp {
			best_exp = fe.expected_score;
			best_min = best_min.max(fe.min_score);
		}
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
}
