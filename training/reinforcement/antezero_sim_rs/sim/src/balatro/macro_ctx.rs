//! All-stakes, all-decks macro context observation group (`MACRO_CTX_F = 24` floats).
//!
//! Surfaces explicit stake-modifier rules, economy pressure, ante pace margins,
//! and proactive Blind-1 boss threat fractions so the policy can plan several
//! shops ahead across all 15 decks and 8 stakes.

use crate::card::{Kind, PlayingCard, SuitTest};
use crate::data::{BlindKind, Joker, Suit, Voucher};
use crate::game::{BlindSlot, Game, State};
use crate::num;
use crate::round::blind_amount;

/// Number of floats in the `macro_ctx` observation group.
pub const MACRO_CTX_F: usize = 24;

fn finite_nonneg(x: f64) -> f64 {
	if x.is_nan() || x <= 0.0 {
		0.0
	} else {
		x.min(f64::MAX)
	}
}

fn boss_debuffs_card(boss: BlindKind, c: &PlayingCard, pareidolia: bool, smeared: bool) -> bool {
	if c.is_stone() {
		return matches!(boss, BlindKind::Pillar if c.played_this_ante)
			|| boss == BlindKind::FinalLeaf;
	}
	match boss {
		BlindKind::Club => c.is_suit(Suit::Clubs, SuitTest::IgnoreDebuff, smeared),
		BlindKind::Goad => c.is_suit(Suit::Spades, SuitTest::IgnoreDebuff, smeared),
		BlindKind::Head => c.is_suit(Suit::Hearts, SuitTest::IgnoreDebuff, smeared),
		BlindKind::Window => c.is_suit(Suit::Diamonds, SuitTest::IgnoreDebuff, smeared),
		BlindKind::Plant => pareidolia || matches!(c.rank.id(), 11..=13),
		BlindKind::Pillar => c.played_this_ante,
		BlindKind::FinalLeaf => true,
		_ => false,
	}
}

/// Writes the 24-float `macro_ctx` group into `out[..MACRO_CTX_F]`.
pub(super) fn write_macro_ctx(
	g: &Game, jokers_reordered: bool, pareidolia: bool, smeared: bool, out: &mut [f32],
) {
	out[..MACRO_CTX_F].fill(0.0);

	// ---- [0..8]: Stake rules & economy pressure ----
	let m = &g.setup.modifiers;
	out[0] = if m.no_blind_reward[BlindSlot::Small] {
		1.0
	} else {
		0.0
	};
	out[1] = if m.enable_eternals_in_shop { 1.0 } else { 0.0 };
	out[2] = if m.enable_perishables_in_shop {
		1.0
	} else {
		0.0
	};
	out[3] = if m.enable_rentals_in_shop { 1.0 } else { 0.0 };

	let mut rental_jokers = 0.0f64;
	let mut expiring_perishables = 0.0f64;
	let mut has_chicot = false;
	let mut has_sellable_joker = false;
	for j in &g.areas.jokers {
		if j.ab.rental {
			rental_jokers += 1.0;
		}
		if j.ab.perishable() && !j.core.debuff && j.ab.perish_tally() <= 2.0 {
			expiring_perishables += 1.0;
		}
		if !j.ab.eternal() {
			has_sellable_joker = true;
		}
		if j.kind == Kind::Joker(Joker::Chicot) && !j.core.debuff {
			has_chicot = true;
		}
	}
	out[4] = num::feat(3.0 * rental_jokers);
	out[5] = num::feat(expiring_perishables);
	out[6] = if m.no_interest {
		0.0
	} else {
		let cap = g.run.interest_cap.max(1.0);
		num::feat(g.run.dollars.clamp(0.0, cap) / cap)
	};
	out[7] = if jokers_reordered { 1.0 } else { 0.0 };

	// ---- [8..14]: Ante pace & baseline resources ----
	let rem_chips = finite_nonneg(g.blind.chips - g.round.chips);
	out[8] = num::feat(rem_chips.ln_1p());
	if g.flow.state == State::SelectingHand && rem_chips > 0.0 {
		let last_score = finite_nonneg(g.run.last_hand_score.floor());
		if last_score > 0.0 {
			let proj = finite_nonneg(g.round.hands_left.max(0.0) * last_score);
			out[9] = num::feat(proj.ln_1p() - rem_chips.ln_1p());
		}
	}
	let base = blind_amount(g.run.ante, m.scaling);
	let scale = g.setup.starting_params.ante_scaling;
	let chips_small = finite_nonneg(base * BlindKind::Small.def().mult * scale).max(1.0);
	let chips_boss = finite_nonneg(base * g.blind_select.boss.def().mult * scale).max(1.0);
	out[10] = num::feat(chips_boss.ln_1p() - chips_small.ln_1p());
	out[11] = num::feat((f64::from(g.run.ante) / 8.0).clamp(0.0, 2.0));
	out[12] = num::feat(g.round.base_hands);
	out[13] = num::feat(g.round.base_discards);

	// ---- [14..24]: Proactive Boss threat (computed from Blind 1 of every Ante) ----
	let boss = g.blind_select.boss;
	let mut total_cards = 0usize;
	let mut debuffed_cards = 0usize;
	for c in g
		.areas
		.deck
		.iter()
		.chain(&g.areas.hand.cards)
		.chain(&g.areas.play)
		.chain(&g.areas.discard)
	{
		total_cards += 1;
		if boss_debuffs_card(boss, c, pareidolia, smeared) {
			debuffed_cards += 1;
		}
	}
	out[14] = if total_cards > 0 {
		num::feat(num::float(debuffed_cards) / num::float(total_cards))
	} else {
		0.0
	};
	let nj = g.areas.jokers.len();
	out[15] = match boss {
		BlindKind::FinalHeart if nj > 0 => num::feat(1.0 / num::float(nj)),
		BlindKind::FinalLeaf if !has_sellable_joker => 1.0,
		_ => 0.0,
	};
	out[16] = if matches!(
		boss,
		BlindKind::House
			| BlindKind::Wheel
			| BlindKind::Fish
			| BlindKind::Mark
			| BlindKind::FinalAcorn
	) {
		1.0
	} else {
		0.0
	};
	// Split Psychic (0.5) from Eye|Mouth|Ox (1.0) inside macro_ctx[17] so shop/build
	// valuation can distinguish "must play 5 cards" (breaks Half Joker!) without changing OBS_SIZE.
	out[17] = if boss == BlindKind::Psychic {
		0.5
	} else if matches!(boss, BlindKind::Eye | BlindKind::Mouth | BlindKind::Ox) {
		1.0
	} else {
		0.0
	};
	out[18] = if matches!(
		boss,
		BlindKind::Water
			| BlindKind::Needle
			| BlindKind::Manacle
			| BlindKind::Hook
			| BlindKind::Tooth
	) {
		1.0
	} else {
		0.0
	};
	out[19] = if matches!(
		boss,
		BlindKind::Wall | BlindKind::FinalVessel | BlindKind::Flint
	) {
		1.0
	} else {
		0.0
	};
	out[20] = if matches!(
		boss,
		BlindKind::FinalAcorn
			| BlindKind::FinalLeaf
			| BlindKind::FinalVessel
			| BlindKind::FinalHeart
			| BlindKind::FinalBell
	) {
		1.0
	} else {
		0.0
	};
	out[21] = if g.blind.disabled || has_chicot {
		1.0
	} else {
		0.0
	};
	let can_reroll = g.history.used_vouchers.contains(Voucher::Retcon)
		|| (g.history.used_vouchers.contains(Voucher::DirectorsCut)
			&& !g.blind_select.boss_rerolled);
	out[22] = if can_reroll { 1.0 } else { 0.0 };
	out[23] = if boss == BlindKind::Ox && g.run.dollars >= 10.0 {
		1.0
	} else {
		0.0
	};
}

#[cfg(test)]
mod tests {
	use super::*;
	use crate::data::Back;
	use crate::inject::Inject;
	use crate::Stake;

	#[test]
	fn stake_flags_reflect_white_through_gold_rules() {
		let mut out = [0.0f32; MACRO_CTX_F];
		let white = Game::new_run("MACRO1", Back::Red, Stake::White);
		write_macro_ctx(&white, false, false, false, &mut out);
		assert_eq!((out[0], out[1], out[2], out[3]), (0.0, 0.0, 0.0, 0.0));
		assert_eq!(out[13], 4.0); // Red deck +1 discard on White

		let blue = Game::new_run("MACRO1", Back::Red, Stake::Blue);
		write_macro_ctx(&blue, false, false, false, &mut out);
		assert_eq!((out[0], out[1], out[2], out[3]), (1.0, 1.0, 0.0, 0.0));
		assert_eq!(out[13], 3.0); // Blue stake -1 discard

		let mut gold = Game::new_run("MACRO1", Back::Black, Stake::Gold);
		gold.inject(Inject::Joker {
			joker: Joker::Joker,
			edition: None,
			eternal: false,
		});
		gold.areas.jokers[0].ab.rental = true;
		write_macro_ctx(&gold, true, false, false, &mut out);
		assert_eq!((out[0], out[1], out[2], out[3]), (1.0, 1.0, 1.0, 1.0));
		assert_eq!(out[4], 3.0); // 1 rental joker -> $3/round
		assert_eq!(out[7], 1.0); // jokers_reordered flag
		assert_eq!(out[12], 3.0); // Black deck -1 hand
	}

	#[test]
	fn proactive_boss_threat_flags_club_plant_wall_and_ox() {
		let mut out = [0.0f32; MACRO_CTX_F];
		let mut g = Game::new_run("MACRO2", Back::Red, Stake::Gold);
		g.blind_select.boss = BlindKind::Club;
		write_macro_ctx(&g, false, false, false, &mut out);
		assert!((out[14] - 0.25).abs() < 1e-5, "13/52 clubs debuffed");

		g.blind_select.boss = BlindKind::Plant;
		write_macro_ctx(&g, false, false, false, &mut out);
		assert!((out[14] - 12.0 / 52.0).abs() < 1e-5, "12/52 face cards");
		write_macro_ctx(&g, false, true, false, &mut out);
		assert!((out[14] - 1.0).abs() < 1e-5, "Pareidolia makes all cards face");

		g.blind_select.boss = BlindKind::Wall;
		write_macro_ctx(&g, false, false, false, &mut out);
		assert_eq!(out[19], 1.0);

		g.blind_select.boss = BlindKind::Ox;
		g.run.dollars = 25.0;
		write_macro_ctx(&g, false, false, false, &mut out);
		assert_eq!(out[17], 1.0);
		assert_eq!(out[23], 1.0);
	}
}
