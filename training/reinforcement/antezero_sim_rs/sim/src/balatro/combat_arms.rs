//! Compact enumerated combat-arm buffer (`State::SelectingHand`) for the
//! Phase 2 Direct Factored Set-Scorer (`Sel_h = arm_sel @ hand_h`, `arm_feats`).
//!
//! For typical hands (`nh <= 8`: `218` plays + `218` discards = `436 <= 512`),
//! writes 100% of legal Play and Discard masks cleanly with exact ordering,
//! `BalEnv::step_select`-compatible `(action, picks)`, and `COMBAT_ARM_F = 24`
//! zero-peeking physics & risk features via [`ScoreEnv`] and [`KnownDeck`].
//! Larger hands (`nh >= 9`) deterministically shortlist up to `320` diverse
//! Plays + `192` Discards cleanly inside `MAX_COMBAT_ARMS = 512`.

use crate::actions::Action;
use crate::card::{CardMask, PlayingCard, SuitTest};
use crate::data::{BlindKind, Joker, Rank, Suit};
use crate::game::{Game, State};
use crate::hand_eval::{self, MAX_EVAL_CARDS};
use crate::num;
use crate::solver::CombatEconWeights;
use crate::solver::bucket::KnownDeck;
use crate::solver::discard::{estimate_typical_ht_scores, eval_discard_side_effects};
use crate::solver::fast_score::ScoreEnv;
use crate::solver::play::{
	candidate_card_orders, encode_play_action_picks, eval_held_keep, is_mask_valid_for_play,
};

use super::{ACT_DISCARD, CoreCtx, MAX_HAND, MAX_PICKS, N_ACTIONS, N_HANDS, core_ctx};

/// Maximum combat arms per `SelectingHand` state (`436 <= 512` covers all `nh <= 8` plays+discards).
pub const MAX_COMBAT_ARMS: usize = 512;
/// Feature width per combat arm in `arm_feats`.
pub const COMBAT_ARM_F: usize = 24;

#[derive(Clone)]
struct ArmCand {
	mask: CardMask,
	is_discard: bool,
	action: i32,
	picks: [i32; MAX_PICKS],
	feats: [f32; COMBAT_ARM_F],
	sort_key: f64,
	keep_priority: bool,
}

fn fill_discard_picks(g: &Game, mask: CardMask) -> [i32; MAX_PICKS] {
	let mut picks = [-1i32; MAX_PICKS];
	let mut k = 0usize;
	for idx in mask.indices() {
		if idx < g.areas.hand.cards.len() && !g.areas.hand.cards[idx].forced.is_locked() && k < MAX_PICKS {
			picks[k] = num::id(idx);
			k += 1;
		}
	}
	picks
}

fn push_with_cap(cands: Vec<ArmCand>, cap: usize, out: &mut Vec<ArmCand>) {
	if cands.len() <= cap {
		out.extend(cands);
		return;
	}
	let mut ordered: Vec<ArmCand> = cands;
	ordered.sort_by(|a, b| {
		b.keep_priority
			.cmp(&a.keep_priority)
			.then(b.sort_key.total_cmp(&a.sort_key))
	});
	ordered.truncate(cap);
	out.extend(ordered);
}

/// Writes up to [`MAX_COMBAT_ARMS`] combat `(Play / Discard)` arms and their
/// [`COMBAT_ARM_F`] physics/risk features for `g` when `g.flow.state == State::SelectingHand`.
/// Returns the number of valid arms written (`0` outside `SelectingHand`).
#[expect(clippy::too_many_arguments, reason = "populates 6 preallocated parallel numpy slices")]
pub(crate) fn write_combat_arms_for_game(
	g: &Game,
	mask_arr: &[u8; N_ACTIONS],
	hide_face_down: bool,
	arm_masks: &mut [i32],
	arm_is_discard: &mut [u8],
	arm_actions: &mut [i32],
	arm_picks: &mut [i32],
	arm_feats: &mut [f32],
	arm_valid: &mut [u8],
) -> usize {
	arm_valid[..MAX_COMBAT_ARMS].fill(0);
	arm_masks[..MAX_COMBAT_ARMS].fill(0);
	arm_is_discard[..MAX_COMBAT_ARMS].fill(0);
	arm_actions[..MAX_COMBAT_ARMS].fill(-1);
	arm_picks[..MAX_COMBAT_ARMS * MAX_PICKS].fill(-1);
	arm_feats[..MAX_COMBAT_ARMS * COMBAT_ARM_F].fill(0.0);

	if g.flow.state != State::SelectingHand {
		return 0;
	}
	let nh = g.areas.hand.cards.len().min(MAX_HAND);
	if nh == 0 {
		return 0;
	}

	let senv = ScoreEnv::from_game(g, hide_face_down);
	let kd = KnownDeck::from_game(g, hide_face_down);
	let w = CombatEconWeights::from_game(g);
	let core: CoreCtx = core_ctx(g, hide_face_down);
	let need = (g.blind.chips - g.round.chips).max(1.0);
	let hands_left = g.round.hands_left.max(1.0);
	let discards_left = g.round.discards_left.max(0.0);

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

	let mut legal = Vec::new();
	g.legal_actions(&mut legal);

	let mut played_buf: Vec<&PlayingCard> = Vec::with_capacity(MAX_EVAL_CARDS);
	let mut held_buf: Vec<&PlayingCard> = Vec::with_capacity(nh);
	let mut play_cands: Vec<ArmCand> = Vec::new();
	let mut disc_cands: Vec<ArmCand> = Vec::new();

	// 1) Enumerate legal PLAY candidates (resolving best Chad/Photo/Glass ordering fast).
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
		let orders = candidate_card_orders(g, &senv, mask, hide_face_down);
		let mut best_order = orders[0].clone();
		let mut best_fe = senv.eval_in_game(g, &played_buf, &held_buf, hide_face_down);
		if orders.len() > 1 {
			for ord in &orders {
				played_buf.clear();
				for &hi in ord {
					played_buf.push(&g.areas.hand.cards[hi]);
				}
				let fe_ord = senv.eval_in_game(g, &played_buf, &held_buf, hide_face_down);
				if (fe_ord.expected_score, fe_ord.min_score) > (best_fe.expected_score, best_fe.min_score) {
					best_fe = fe_ord;
					best_order.clone_from(ord);
				}
			}
		}

		let (act_id, picks) = encode_play_action_picks(g, mask_arr, top.hand, &best_order);
		if act_id < 0 || usize::try_from(act_id).is_ok_and(|u| mask_arr.get(u).copied().unwrap_or(0) == 0) {
			continue;
		}

		let is_min_lethal = best_fe.min_score >= need;
		let is_exp_lethal = best_fe.expected_score >= need;
		let is_bb_clean = has_blackboard
			&& held_buf
				.iter()
				.all(|c| !(hide_face_down && c.core.face_down) && c.is_black(senv.has_smeared));
		let is_sq = has_square && mask.len() == 4;
		let is_dna_sixth = mask.len() == 1
			&& (has_dna
				|| (has_sixth
					&& played_buf[0].rank == Rank::Six
					&& !(hide_face_down && played_buf[0].core.face_down)
					&& !played_buf[0].core.debuff));
		let scoring_cnt = if senv.has_splash {
			mask.len()
		} else {
			let mut sc = top.mask.count_ones() as usize;
			for c in &played_buf {
				if c.is_stone() {
					sc += 1;
				}
			}
			sc.min(mask.len())
		};
		let held_keep = if !is_min_lethal {
			eval_held_keep(g, &senv, &held_buf, mask.len(), hide_face_down)
		} else {
			0.0
		};
		let chip_ratio = (best_fe.expected_score / need).clamp(0.0, 2.0);
		let min_ratio = (best_fe.min_score / need).clamp(0.0, 2.0);
		let pace = ((best_fe.expected_score * hands_left) / need).clamp(0.0, 2.0);
		let lvl = senv.hands[top.hand].level;

		let mut feats = [0.0f32; COMBAT_ARM_F];
		feats[0] = 1.0;
		feats[1] = 0.0;
		feats[2] = num::feat(f64::from(u32::try_from(mask.len()).unwrap_or(0)) / 5.0);
		feats[3] = num::feat((best_fe.expected_score.max(0.0) + 1.0).ln() / 20.0);
		feats[4] = num::feat(chip_ratio);
		feats[5] = num::feat(min_ratio);
		feats[6] = if is_min_lethal && !best_fe.debuffed_hand { 1.0 } else { 0.0 };
		feats[7] = if is_exp_lethal && !best_fe.debuffed_hand { 1.0 } else { 0.0 };
		feats[8] = if best_fe.debuffed_hand { 1.0 } else { 0.0 };
		feats[9] = num::feat(f64::from(u32::try_from(hti).unwrap_or(0)) / 11.0);
		feats[10] = num::feat((lvl / 20.0).clamp(0.0, 1.0));
		feats[11] = num::feat((best_fe.econ_delta / 10.0).clamp(-2.0, 4.0));
		feats[12] = num::feat((best_fe.end_round_econ / 10.0).clamp(-2.0, 4.0));
		feats[13] = num::feat((best_fe.held_value / 5.0).clamp(0.0, 4.0));
		feats[14] = num::feat((best_fe.scale_delta / 3.0).clamp(-2.0, 4.0));
		feats[15] = num::feat(f64::from(u32::try_from(best_fe.glass_count).unwrap_or(0)) / 5.0);
		feats[16] = if best_fe.resets_bus { 1.0 } else { 0.0 };
		feats[17] = if best_fe.resets_obelisk { 1.0 } else { 0.0 };
		feats[18] = if is_bb_clean { 1.0 } else { 0.0 };
		feats[19] = if is_sq { 1.0 } else { 0.0 };
		feats[20] = if is_dna_sixth { 1.0 } else { 0.0 };
		feats[21] = num::feat(pace);
		feats[22] = num::feat(f64::from(u32::try_from(scoring_cnt).unwrap_or(0)) / 5.0);
		feats[23] = if best_fe.blind_triggered { 1.0 } else { 0.0 };

		let sort_key = if best_fe.debuffed_hand {
			-10.0 + best_fe.econ_delta * w.w_dollar
		} else if is_min_lethal {
			100.0
				+ (best_fe.econ_delta + best_fe.end_round_econ) * w.w_dollar
				+ best_fe.held_value * w.w_blue_seal
				+ best_fe.scale_delta * w.w_scale_tick
		} else {
			chip_ratio * 10.0
				+ (best_fe.expected_score.max(0.0) + 1.0).ln() * 0.25
				+ best_fe.econ_delta * w.w_dollar
				+ best_fe.held_value * w.w_blue_seal
				+ best_fe.scale_delta * w.w_scale_tick
				+ held_keep
		};

		play_cands.push(ArmCand {
			mask,
			is_discard: false,
			action: act_id,
			picks,
			feats,
			sort_key,
			keep_priority: is_dna_sixth || is_min_lethal,
		});
	}

	// 2) Enumerate legal DISCARD candidates when discards remain.
	if discards_left > 0.5 && mask_arr.get(ACT_DISCARD).copied().unwrap_or(0) != 0 {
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
		senv_after.discards_left = (discards_left - 1.0).max(0.0);
		let typical_scores = estimate_typical_ht_scores(g, &senv_after, &kd, nh, hide_face_down);
		let per_hand_pace = need / hands_left;
		let rem_deck = num::float(kd.draw_pile_len.max(1));
		let mut kept_refs: Vec<&PlayingCard> = Vec::with_capacity(nh);
		let act_disc = num::id(ACT_DISCARD);

		for &act in &legal {
			let Action::Discard(dm) = act else {
				continue;
			};
			if !dm.fits(nh) {
				continue;
			}
			let (econ_gain, scale_gain, lost_cost, any_special) = eval_discard_side_effects(
				g,
				&senv,
				dm,
				nh,
				hide_face_down,
				&w,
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
			kept_refs.clear();
			let mut kept_black = true;
			let mut kept_pairs = 0u32;
			let mut kept_rank = [0u8; 16];
			let mut kept_suit = [0u8; 4];
			for (idx, c) in g.areas.hand.cards.iter().enumerate().take(nh) {
				if !dm.contains(idx) && !(hide_face_down && c.core.face_down) {
					kept_refs.push(c);
					if !c.is_black(senv.has_smeared) {
						kept_black = false;
					}
					if !c.core.debuff {
						if !c.is_stone() {
							let ri = usize::from(c.rank.id()).min(15);
							kept_rank[ri] = kept_rank[ri].saturating_add(1);
							if kept_rank[ri] == 2 {
								kept_pairs += 1;
							}
						}
						for (si, st) in Suit::ALL.into_iter().enumerate() {
							if c.is_suit(st, SuitTest::Flush, senv.has_smeared) {
								kept_suit[si] += 1;
							}
						}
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
			let mut p_1hand = 0.0f64;
			let mut p_pace = 0.0f64;
			let mut max_weighted = 0.0f64;
			for (hti, &p) in probs.iter().enumerate() {
				let sc = typical_scores[hti];
				if sc <= 0.0 {
					continue;
				}
				if sc >= need {
					p_1hand = p_1hand.max(p);
				}
				if sc >= per_hand_pace {
					p_pace = p_pace.max(p);
				}
				max_weighted = max_weighted.max(p * (sc / need).clamp(0.0, 1.5));
			}
			// Approximate expected best-hand score ratio across hand types ordered by typical score.
			let mut ht_order: [usize; N_HANDS] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
			ht_order.sort_by(|&a, &b| typical_scores[b].total_cmp(&typical_scores[a]));
			let mut exp_best_ratio = 0.0f64;
			let mut rem_prob = 1.0f64;
			for hti in ht_order {
				let sc = typical_scores[hti];
				let p = probs[hti].clamp(0.0, 1.0);
				if sc > 0.0 && p > 0.0 {
					exp_best_ratio += rem_prob * p * (sc / need).clamp(0.0, 2.0);
					rem_prob *= 1.0 - p;
				}
			}
			let boss_play_restrict = !senv.blind_disabled
				&& matches!(
					senv.blind_kind,
					Some(BlindKind::Psychic | BlindKind::Eye | BlindKind::Mouth)
				);
			let max_suit = kept_suit.into_iter().max().unwrap_or(0);
			let mut feats = [0.0f32; COMBAT_ARM_F];
			feats[0] = 0.0;
			feats[1] = 1.0;
			feats[2] = num::feat(f64::from(u32::try_from(dm.len()).unwrap_or(0)) / 5.0);
			feats[3] = num::feat((num::float(draw_n) / rem_deck).clamp(0.0, 1.0));
			feats[4] = num::feat(p_1hand.clamp(0.0, 1.0));
			feats[5] = num::feat(p_pace.clamp(0.0, 1.0));
			feats[6] = num::feat(max_weighted.clamp(0.0, 1.5));
			feats[7] = num::feat(exp_best_ratio.clamp(0.0, 2.0));
			feats[8] = num::feat(f64::from(u32::try_from(max_suit).unwrap_or(0)) / 5.0);
			feats[9] = num::feat(f64::from(kept_pairs) / 2.0);
			feats[10] = num::feat((hands_left / 5.0).clamp(0.0, 2.0));
			feats[11] = num::feat((econ_gain * 4.0).clamp(-2.0, 4.0));
			feats[13] = num::feat((-lost_cost * 8.0).clamp(-4.0, 0.0));
			feats[14] = num::feat((scale_gain * 4.0).clamp(-2.0, 4.0));
			feats[15] = if boss_play_restrict { 1.0 } else { 0.0 };
			feats[18] = if has_blackboard && kept_black { 1.0 } else { 0.0 };
			feats[20] = if any_special { 1.0 } else { 0.0 };
			feats[21] = num::feat((discards_left / 4.0).clamp(0.0, 1.0));
			feats[22] = if dm.len() == 1 { 1.0 } else { 0.0 };

			let sort_key = p_1hand * 3.0 + p_pace * 1.5 + max_weighted + (econ_gain + scale_gain - lost_cost) * 4.0;
			let keep_prio = any_special || dm.len() == 1 || (has_blackboard && kept_black);
			disc_cands.push(ArmCand {
				mask: dm,
				is_discard: true,
				action: act_disc,
				picks: fill_discard_picks(g, dm),
				feats,
				sort_key,
				keep_priority: keep_prio,
			});
		}
	}

	let total = play_cands.len() + disc_cands.len();
	let mut merged: Vec<ArmCand> = Vec::with_capacity(total.min(MAX_COMBAT_ARMS));
	if total <= MAX_COMBAT_ARMS {
		merged.extend(play_cands);
		merged.extend(disc_cands);
	} else {
		let play_cap = if disc_cands.is_empty() {
			MAX_COMBAT_ARMS
		} else {
			320.max(MAX_COMBAT_ARMS.saturating_sub(disc_cands.len()))
		};
		push_with_cap(play_cands, play_cap, &mut merged);
		let disc_cap = MAX_COMBAT_ARMS.saturating_sub(merged.len());
		push_with_cap(disc_cands, disc_cap, &mut merged);
	}

	// Deterministic tie-broken ordering: Plays first, then Discards, by descending mask bits or score.
	merged.sort_by(|a, b| {
		a.is_discard
			.cmp(&b.is_discard)
			.then(b.sort_key.total_cmp(&a.sort_key))
			.then(a.mask.bits().cmp(&b.mask.bits()))
	});
	let count = merged.len().min(MAX_COMBAT_ARMS);
	for (i, arm) in merged.into_iter().take(count).enumerate() {
		arm_masks[i] = i32::try_from(arm.mask.bits()).unwrap_or(0);
		arm_is_discard[i] = u8::from(arm.is_discard);
		arm_actions[i] = arm.action;
		arm_picks[i * MAX_PICKS..(i + 1) * MAX_PICKS].copy_from_slice(&arm.picks);
		arm_feats[i * COMBAT_ARM_F..(i + 1) * COMBAT_ARM_F].copy_from_slice(&arm.feats);
		arm_valid[i] = 1;
	}
	count
}
