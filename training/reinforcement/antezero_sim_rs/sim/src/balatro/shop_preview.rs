//! Shop, Pack, and BlindSelect capacity and item-delta preview encoding (`Stage A`).
//!
//! Wraps [`crate::obs::build_preview`] and [`BuildPreview::item_feats`] into
//! fixed-size observation groups appended after `play_masks` (`OBS_SIZE = 9144`),
//! keeping offsets `0..8928` unchanged while strictly enforcing zero-peeking and
//! `hide_face_down` hygiene.

use super::obs::{MAX_BOOST, MAX_CONS, MAX_JOKERS, MAX_PACK, MAX_SHOP, MAX_VOUCH};
use crate::card::{AnyCard, CardLike};
use crate::data::{Edition, Joker};
use crate::game::{BlindSlot, Game, State};
use crate::joker::{Op, Pass, Special, order_role};
use crate::num;
use crate::obs::{BuildPreview, ItemZone, PREVIEW_TOK, build_preview};

/// Number of global shop/blind capacity context features in `shop_cap_ctx`.
pub const SHOP_CAP_CTX_F: usize = 16;
/// Columns per item slot preview (`[gain, ratio, p_clear, mark]`).
pub const ITEM_PREVIEW_F: usize = PREVIEW_TOK;
/// Economy consequence context & item feature widths (`Phase E1`).
pub const SHOP_ECON_CTX_F: usize = 16;
pub const SHOP_ECON_ITEM_F: usize = 6;
pub const BOOSTER_ECON_F: usize = 6;
pub const JOKER_ECON_F: usize = 4;
pub const SHOP_ECON_TOTAL_F: usize = SHOP_ECON_CTX_F
	+ MAX_SHOP * SHOP_ECON_ITEM_F
	+ MAX_BOOST * BOOSTER_ECON_F
	+ MAX_JOKERS * JOKER_ECON_F;

#[inline]
fn interest_bracket(dollars: f64, cap: f64) -> f64 {
	let c = cap.max(0.0);
	(dollars.clamp(0.0, c) / 5.0).floor()
}

/// Resolves the non-copy joker target of a `Blueprint`/`Brainstorm` at `idx` (handles chains).
pub(super) fn resolve_copy_target(jokers: &[crate::card::Card], start: usize) -> Option<Joker> {
	let nj = jokers.len();
	let mut cur = start;
	let mut visited = 0u32;
	while cur < nj && (visited & (1u32 << cur)) == 0 {
		visited |= 1u32 << cur;
		let j = jokers[cur].joker()?;
		if jokers[cur].core.debuff {
			return None;
		}
		match j {
			Joker::Blueprint => cur += 1,
			Joker::Brainstorm => cur = 0,
			_ => return Some(j),
		}
	}
	None
}

/// Detects sub-optimal joker ordering in O(nj) without breaking `BuildPreview` caching:
/// - `+Mult` / Holographic sitting right of `xMult` / Polychrome
/// - `Blueprint` at rightmost / `Brainstorm` at leftmost
/// - `BlindSelect` with `Burglar`/`Cartomancer`/`Certificate`/`Marble` not copied by active `Blueprint`/`Brainstorm`
/// - `Shop` with `Perkeo` (+ held consumable) not copied by active `Blueprint`/`Brainstorm`
/// - Active `Brainstorm` (not at index 0) copying a non-scoring joker when an `xMult`/`Polychrome` joker exists elsewhere
fn structural_order_suboptimal(g: &Game) -> f32 {
	let jokers = &g.areas.jokers;
	if jokers.len() < 2 {
		return 0.0;
	}
	let mut has_burglar = false;
	let mut has_cartomancer = false;
	let mut has_certificate = false;
	let mut has_marble = false;
	let mut has_perkeo = false;
	let mut has_scoring_mul = false;
	let mut copiers: Vec<usize> = Vec::new();
	let mut brainstorms: Vec<usize> = Vec::new();

	let mut seen_mul = false;
	for (i, c) in jokers.iter().enumerate() {
		let Some(j) = c.joker() else {
			continue;
		};
		let role = order_role(j);
		if role.special == Some(Special::Copies) {
			if (j == Joker::Blueprint && i + 1 == jokers.len())
				|| (j == Joker::Brainstorm && i == 0)
			{
				return 1.0;
			}
			if !c.core.debuff {
				copiers.push(i);
				if j == Joker::Brainstorm {
					brainstorms.push(i);
				}
			}
			continue;
		}
		let is_mul = c.core.edition == Some(Edition::Polychrome)
			|| matches!(role.mult, Some((Pass::Main, Op::Mul)));
		if !c.core.debuff {
			match j {
				Joker::Burglar => has_burglar = true,
				Joker::Cartomancer => has_cartomancer = true,
				Joker::Certificate => has_certificate = true,
				Joker::Marble => has_marble = true,
				Joker::Perkeo => has_perkeo = true,
				_ => {}
			}
			if is_mul {
				has_scoring_mul = true;
			}
		}
		let is_add = !is_mul
			&& (c.core.edition == Some(Edition::Holo)
				|| matches!(role.mult, Some((Pass::Main, Op::Add))));
		let protected_cerem_or_fodder = g.flow.state == State::BlindSelect
			&& (j == Joker::Ceremonial
				|| (i > 0 && jokers[i - 1].is_joker(Joker::Ceremonial) && !jokers[i - 1].core.debuff));
		if seen_mul && is_add && !protected_cerem_or_fodder {
			return 1.0;
		}
		if is_mul {
			seen_mul = true;
		}
	}

	let want_cart = has_cartomancer
		&& num::float(g.areas.consumables.len()) < g.areas.limits.consumables.limit;
	let has_blind_copier_target =
		g.flow.state == State::BlindSelect && (has_burglar || want_cart || has_certificate || has_marble);
	let has_shop_perkeo_target =
		g.flow.state == State::Shop && has_perkeo && !g.areas.consumables.is_empty();

	if !copiers.is_empty() {
		if has_blind_copier_target {
			for &ci in &copiers {
				let ok = match resolve_copy_target(jokers, ci) {
					Some(Joker::Burglar) => true,
					Some(Joker::Cartomancer) => want_cart && !has_burglar,
					Some(Joker::Certificate) => !has_burglar && !want_cart,
					Some(Joker::Marble) => !has_burglar && !want_cart && !has_certificate,
					_ => false,
				};
				if !ok {
					return 1.0;
				}
			}
		} else if has_shop_perkeo_target {
			for &ci in &copiers {
				if resolve_copy_target(jokers, ci) != Some(Joker::Perkeo) {
					return 1.0;
				}
			}
		} else if has_scoring_mul && !brainstorms.is_empty() {
			let lead_ed = jokers[0].core.edition;
			let lead_is_ed_scoring = matches!(lead_ed, Some(Edition::Polychrome | Edition::Holo));
			for &bi in &brainstorms {
				let target_is_scoring = match resolve_copy_target(jokers, bi) {
					Some(t) => order_role(t).mult.is_some() || lead_is_ed_scoring,
					None => false,
				};
				if !target_is_scoring {
					return 1.0;
				}
			}
		}
	}

	// Ceremonial Dagger protection & fodder placement in BlindSelect.
	if g.flow.state == State::BlindSelect {
		let is_high_value_carry = |c: &crate::card::Card| -> bool {
			if c.core.edition == Some(Edition::Polychrome) {
				return true;
			}
			let Some(j) = c.joker() else {
				return false;
			};
			let r = order_role(j);
			r.special == Some(Special::Copies) || matches!(r.mult, Some((Pass::Main, Op::Mul)))
		};
		for (i, c) in jokers.iter().enumerate() {
			if c.core.debuff || !c.is_joker(Joker::Ceremonial) {
				continue;
			}
			if let Some(rn) = jokers.get(i + 1)
				&& !rn.ab.eternal()
				&& is_high_value_carry(rn)
			{
				return 1.0; // About to slice a non-eternal carry!
			}
			let right_blocked = i + 1 >= jokers.len() || jokers[i + 1].ab.eternal();
			if right_blocked {
				let has_fodder = jokers.iter().enumerate().any(|(k, oc)| {
					k != i
						&& !oc.ab.eternal()
						&& !oc.is_joker(Joker::Ceremonial)
						&& oc.core.sell_cost <= 3.0
						&& !is_high_value_carry(oc)
				});
				if has_fodder {
					return 1.0; // Cheap non-eternal fodder available but not right of Dagger!
				}
			}
		}
	}
	0.0
}

fn fill_zone_previews<T: CardLike>(
	pv: &mut BuildPreview,
	g: &Game,
	zone: ItemZone,
	items: &[T],
	max_slots: usize,
	hide_face_down: bool,
	out: &mut [f32],
) {
	for (i, item) in items.iter().take(max_slots).enumerate() {
		if hide_face_down && item.core().face_down {
			continue;
		}
		if let Some(feat) = pv.item_feats(g, zone, i) {
			let cols = feat.to_columns();
			out[i * ITEM_PREVIEW_F..(i + 1) * ITEM_PREVIEW_F].copy_from_slice(&cols);
		}
	}
}

/// Writes `shop_cap_ctx` (`16`), `shop_preview` (`8x4`), `voucher_preview` (`4x4`),
/// `pack_preview` (`8x4`), `joker_preview` (`20x4`), and `cons_preview` (`10x4`)
/// into `out` (`216` floats total). Emits exact zeros outside `Shop | Pack | BlindSelect`,
/// and when `hide_face_down` observes a face-down joker.
pub(super) fn write_shop_previews(
	g: &Game,
	hide_face_down: bool,
	cache: &mut Vec<BuildPreview>,
	out: &mut [f32],
) {
	out.fill(0.0);
	if hide_face_down && g.areas.jokers.iter().any(|j| j.core.face_down) {
		return;
	}
	let jokers_free =
		((g.areas.limits.jokers.limit - num::float(g.areas.jokers.len())).clamp(-2.0, 10.0) / 5.0)
			as f32;
	let order_subopt = structural_order_suboptimal(g);
	let pack_count = if g.pack.open.is_some() {
		g.areas.pack_cards.len().min(MAX_PACK)
	} else {
		0
	};
	let Some(pv) = build_preview(g, cache) else {
		return;
	};

	let (cap_out, rest) = out.split_at_mut(SHOP_CAP_CTX_F);
	let (shop_out, rest) = rest.split_at_mut(MAX_SHOP * ITEM_PREVIEW_F);
	let (vouch_out, rest) = rest.split_at_mut(MAX_VOUCH * ITEM_PREVIEW_F);
	let (pack_out, rest) = rest.split_at_mut(MAX_PACK * ITEM_PREVIEW_F);
	let (joker_out, cons_out) = rest.split_at_mut(MAX_JOKERS * ITEM_PREVIEW_F);

	cap_out[0] = 1.0;
	cap_out[1] = pv.cap_boss.log_ratio();
	cap_out[2] = pv.cap_boss.ratio_feat();
	cap_out[3] = num::feat(pv.cap_boss.p_clear);
	cap_out[4] = pv.cap_next.log_ratio();
	cap_out[5] = pv.cap_next.ratio_feat();
	cap_out[6] = num::feat(pv.cap_next.p_clear);
	cap_out[7] = if pv.next == pv.boss { 1.0 } else { 0.0 };
	cap_out[8] = num::feat(pv.cap_boss.chips.max(0.0).ln_1p());
	cap_out[9] = num::feat(pv.cap_next.chips.max(0.0).ln_1p());
	cap_out[10] = num::feat(pv.cap_boss.hands / 5.0);
	cap_out[11] = num::feat(pv.cap_next.hands / 5.0);
	cap_out[12] = num::feat((1.0 - pv.cap_boss.ratio()).clamp(0.0, 1.0));
	cap_out[13] = num::feat((1.0 - pv.cap_next.ratio()).clamp(0.0, 1.0));
	cap_out[14] = jokers_free;
	cap_out[15] = order_subopt;

	fill_zone_previews(
		pv,
		g,
		ItemZone::ShopCard,
		&g.areas.shop_jokers,
		MAX_SHOP,
		hide_face_down,
		shop_out,
	);
	fill_zone_previews(
		pv,
		g,
		ItemZone::ShopVoucher,
		&g.areas.shop_vouchers,
		MAX_VOUCH,
		hide_face_down,
		vouch_out,
	);
	fill_zone_previews(
		pv,
		g,
		ItemZone::Pack,
		&g.areas.pack_cards[..pack_count],
		MAX_PACK,
		hide_face_down,
		pack_out,
	);
	// Face-down jokers already returned early above; each joker slot here is visible.
	fill_zone_previews(
		pv,
		g,
		ItemZone::Joker,
		&g.areas.jokers,
		MAX_JOKERS,
		false,
		joker_out,
	);
	fill_zone_previews(
		pv,
		g,
		ItemZone::Consumable,
		&g.areas.consumables,
		MAX_CONS,
		hide_face_down,
		cons_out,
	);
}

/// Estimates expected per-round dollar value of economy jokers (zero-peeking) so
/// `shop_econ_items` / `joker_econ` surface `Matador`, `Golden`, `Cloud9`, `Rocket`,
/// `Mail`, `ReservedParking`, `Business`, `ToDoList`, `Satellite`, `RoughGem`, `Trading`, etc.
fn est_econ_joker_ev(g: &Game, c: &crate::card::Card, _hide_face_down: bool) -> f32 {
	if c.core.debuff {
		return 0.0;
	}
	let Some(j) = c.joker() else {
		return 0.0;
	};
	let ev = match j {
		Joker::Golden => 4.0,
		Joker::Rocket => c.ab.dollars.clamp(1.0, 20.0),
		Joker::Cloud9 => {
			let n9 = g
				.areas
				.deck
				.iter()
				.chain(&g.areas.hand.cards)
				.chain(&g.areas.play)
				.chain(&g.areas.discard)
				.filter(|pc| !pc.is_stone() && pc.rank.id() == 9)
				.count();
			num::float(n9).min(12.0)
		}
		Joker::Mail => {
			let target = g.round.mail_rank.rank;
			let n = g
				.areas
				.deck
				.iter()
				.chain(&g.areas.hand.cards)
				.chain(&g.areas.play)
				.chain(&g.areas.discard)
				.filter(|pc| !pc.is_stone() && pc.rank == target)
				.count();
			(num::float(n).min(3.0) * 5.0).min(15.0)
		}
		Joker::Trading => 3.0,
		Joker::TodoList => 4.0,
		Joker::Satellite => f64::from(g.history.planets_used.count()).min(12.0),
		Joker::Egg => 3.0,
		Joker::Gift => (num::float(g.areas.jokers.len() + g.areas.consumables.len())).min(8.0),
		Joker::ReservedParking => {
			let pareidolia = g.areas.jokers.iter().any(|jk| !jk.core.debuff && jk.is_joker(Joker::Pareidolia));
			let faces = g
				.areas
				.deck
				.iter()
				.chain(&g.areas.hand.cards)
				.chain(&g.areas.play)
				.chain(&g.areas.discard)
				.filter(|pc| !pc.core.debuff && pc.is_face(pareidolia))
				.count();
			(num::float(faces) / 10.0).min(4.0)
		}
		Joker::Business => 3.0,
		Joker::RoughGem => {
			let smeared = g.areas.jokers.iter().any(|jk| !jk.core.debuff && jk.is_joker(Joker::Smeared));
			let dias = g
				.areas
				.deck
				.iter()
				.chain(&g.areas.hand.cards)
				.chain(&g.areas.play)
				.chain(&g.areas.discard)
				.filter(|pc| {
					!pc.core.debuff
						&& pc.is_suit(crate::data::Suit::Diamonds, crate::card::SuitTest::Scoring, smeared)
				})
				.count();
			(num::float(dias) / 5.0).min(4.0)
		}
		Joker::Matador => {
			let boss = g.blind_select.boss;
			if matches!(
				boss,
				crate::data::BlindKind::Club
					| crate::data::BlindKind::Goad
					| crate::data::BlindKind::Head
					| crate::data::BlindKind::Window
					| crate::data::BlindKind::Plant
					| crate::data::BlindKind::Pillar
					| crate::data::BlindKind::Psychic
					| crate::data::BlindKind::Eye
					| crate::data::BlindKind::Mouth
					| crate::data::BlindKind::Ox
					| crate::data::BlindKind::Tooth
					| crate::data::BlindKind::Arm
			) {
				8.0
			} else {
				0.0
			}
		}
		Joker::DelayedGrat => 2.0,
		Joker::MidasMask => 4.0,
		Joker::Faceless => 3.0,
		Joker::Hallucination => 3.0,
		Joker::Cartomancer => 3.0,
		Joker::Vagabond => {
			if g.run.dollars <= 4.0 {
				4.0
			} else {
				0.0
			}
		}
		Joker::Chaos => 4.0,
		Joker::Burglar => 3.0,
		_ => 0.0,
	};
	let net = ev - if c.ab.rental { 3.0 } else { 0.0 };
	(net / 15.0).clamp(-1.0, 2.0) as f32
}

/// Writes `shop_econ_ctx` (`16`), `shop_econ_items` (`8×6`), `booster_econ` (`4×6`),
/// and `joker_econ` (`20×4`) into `out` (`168` floats total). Emits exact zeros
/// outside `Shop | BlindSelect | OpenPack` and when `hide_face_down` observes a face-down joker.
pub(super) fn write_shop_econ(g: &Game, hide_face_down: bool, out: &mut [f32]) {
	out[..SHOP_ECON_TOTAL_F].fill(0.0);
	let in_macro = matches!(g.flow.state, State::Shop | State::BlindSelect) || g.pack.open.is_some();
	if !in_macro {
		if g.flow.state == State::SelectingHand
			&& g.blind.is_boss()
			&& !g.blind.disabled
			&& !(hide_face_down && g.areas.jokers.iter().any(|j| j.core.face_down))
		{
			let joker_off = SHOP_ECON_CTX_F
				+ MAX_SHOP * SHOP_ECON_ITEM_F
				+ MAX_BOOST * BOOSTER_ECON_F;
			let joker_out = &mut out[joker_off..SHOP_ECON_TOTAL_F];
			for (i, j) in g.areas.jokers.iter().take(MAX_JOKERS).enumerate() {
				if !j.core.debuff && !j.ab.eternal() && j.is_joker(Joker::Luchador) {
					let row = &mut joker_out[i * JOKER_ECON_F..(i + 1) * JOKER_ECON_F];
					row[0] = 1.0;
					row[3] = 1.0;
				}
			}
		}
		return;
	}
	if hide_face_down && g.areas.jokers.iter().any(|j| j.core.face_down) {
		return;
	}

	let (ctx_out, rest) = out[..SHOP_ECON_TOTAL_F].split_at_mut(SHOP_ECON_CTX_F);
	let (shop_out, rest) = rest.split_at_mut(MAX_SHOP * SHOP_ECON_ITEM_F);
	let (boost_out, joker_out) = rest.split_at_mut(MAX_BOOST * BOOSTER_ECON_F);

	let dollars = g.run.dollars;
	let cap = g.run.interest_cap.max(0.0);
	let cur_bracket = interest_bracket(dollars, cap);
	let spendable = dollars - g.run.bankrupt_at;
	let reroll_cost = g.shop.reroll_cost;
	let post_reroll = dollars - reroll_cost;
	let post_reroll_bracket = interest_bracket(post_reroll, cap);
	let to_next = if dollars < cap {
		5.0 - dollars.max(0.0).rem_euclid(5.0)
	} else {
		0.0
	};

	let aff_boosters = if g.shop.open {
		g.areas
			.shop_boosters
			.iter()
			.take(MAX_BOOST)
			.filter(|c| c.core.cost <= 0.0 || spendable >= c.core.cost)
			.count()
	} else {
		0
	};
	let aff_shop = if g.shop.open {
		g.areas
			.shop_jokers
			.iter()
			.take(MAX_SHOP)
			.filter(|c| {
				let cost = c.core().cost;
				cost <= 0.0 || spendable >= cost
			})
			.count()
	} else {
		0
	};
	let rental_cnt = g.areas.jokers.iter().filter(|j| j.ab.rental).count();
	let perish_le2 = g
		.areas
		.jokers
		.iter()
		.filter(|j| j.ab.perishable() && !j.core.debuff && j.ab.perish_tally() <= 2.0)
		.count();

	ctx_out[0] = 1.0;
	ctx_out[1] = num::feat((dollars / 25.0).clamp(-1.0, 4.0));
	ctx_out[2] = num::feat(cur_bracket / 5.0);
	ctx_out[3] = num::feat((reroll_cost / 10.0).clamp(0.0, 4.0));
	ctx_out[4] = if post_reroll_bracket < cur_bracket { 1.0 } else { 0.0 };
	ctx_out[5] = if post_reroll >= cap { 1.0 } else { 0.0 };
	ctx_out[6] = num::feat((post_reroll / 25.0).clamp(-1.0, 4.0));
	ctx_out[7] = num::feat((to_next / 5.0).clamp(0.0, 1.0));
	ctx_out[8] = num::feat(((spendable - dollars).max(0.0) / 20.0).clamp(0.0, 2.0));
	ctx_out[9] = if num::float(g.areas.jokers.len()) >= g.areas.limits.jokers.limit {
		1.0
	} else {
		0.0
	};
	ctx_out[10] = if num::float(g.areas.consumables.len()) >= g.areas.limits.consumables.limit {
		1.0
	} else {
		0.0
	};
	ctx_out[11] = num::feat(num::float(aff_boosters) / 4.0);
	ctx_out[12] = num::feat(num::float(aff_shop) / 8.0);
	ctx_out[13] = num::feat((num::float(rental_cnt) / 5.0).clamp(0.0, 2.0));
	ctx_out[14] = num::feat((num::float(perish_le2) / 5.0).clamp(0.0, 2.0));
	ctx_out[15] = if g.blind_select.on_deck == Some(BlindSlot::Boss) {
		1.0
	} else {
		0.0
	};

	if g.shop.open {
		for (i, item) in g.areas.shop_jokers.iter().take(MAX_SHOP).enumerate() {
			let cost = item.core().cost;
			let post_d = dollars - cost;
			let d_bracket = interest_bracket(post_d, cap) - cur_bracket;
			let mut econ_ev = 0.0f32;
			if !(hide_face_down && item.core().face_down) {
				if let AnyCard::Card(cc) = item {
					econ_ev = est_econ_joker_ev(g, cc, hide_face_down);
				}
			}
			let row = &mut shop_out[i * SHOP_ECON_ITEM_F..(i + 1) * SHOP_ECON_ITEM_F];
			row[0] = 1.0;
			row[1] = if cost <= 0.0 || spendable >= cost { 1.0 } else { 0.0 };
			row[2] = num::feat((post_d / 25.0).clamp(-1.0, 4.0));
			row[3] = num::feat(d_bracket / 5.0);
			// Encode net per-round econ EV directly (including -$3 rental upkeep; sticker flags
			// already live in `shop_jokers` CARD_F), preserving row[4] = post_d >= cap & OBS_SIZE = 9487.
			row[4] = if post_d >= cap { 1.0 } else { 0.0 };
			row[5] = num::feat(econ_ev.clamp(-1.0, 2.0).into());
		}
		for (i, b) in g.areas.shop_boosters.iter().take(MAX_BOOST).enumerate() {
			let cost = b.core.cost;
			let post_d = dollars - cost;
			let d_bracket = interest_bracket(post_d, cap) - cur_bracket;
			let row = &mut boost_out[i * BOOSTER_ECON_F..(i + 1) * BOOSTER_ECON_F];
			row[0] = 1.0;
			row[1] = if cost <= 0.0 || spendable >= cost { 1.0 } else { 0.0 };
			row[2] = num::feat((post_d / 25.0).clamp(-1.0, 4.0));
			row[3] = num::feat(d_bracket / 5.0);
			row[4] = if post_d >= cap { 1.0 } else { 0.0 };
			row[5] = num::feat((cost / 10.0).clamp(0.0, 2.0));
		}
	}

	for (i, j) in g.areas.jokers.iter().take(MAX_JOKERS).enumerate() {
		let row = &mut joker_out[i * JOKER_ECON_F..(i + 1) * JOKER_ECON_F];
		row[0] = 1.0;
		let eternal = j.ab.eternal();
		let econ_ev = if hide_face_down && j.core.face_down {
			0.0
		} else {
			est_econ_joker_ev(g, j, hide_face_down)
		};
		let d_bracket = if eternal {
			0.0
		} else {
			interest_bracket(dollars + j.core.sell_cost, cap) - cur_bracket
		};
		row[1] = num::feat(d_bracket / 5.0);
		row[2] = num::feat(econ_ev.clamp(-1.0, 2.0).into());
		row[3] = if !eternal && j.ab.perishable() {
			if j.ab.perish_tally() <= 1.0 {
				1.0
			} else if j.ab.perish_tally() <= 2.0 {
				0.5
			} else {
				0.0
			}
		} else {
			0.0
		};
	}
}

#[cfg(test)]
mod tests {
	use crate::balatro::{
		ACT_END_SHOP, ACT_REORDER_JOKERS, BalConfig, BalEnv, HS_CTX, N_ACTIONS, N_SEL_VERBS,
		OBS_GROUPS, OBS_SIZE, SEL_F,
	};
	use crate::card::AnyCard;
	use crate::data::{Back, Joker, Planet};
	use crate::game::{Game, State};
	use crate::inject::{Consumable, Inject};
	use crate::obs::PREVIEW_CACHE;
	use crate::{Action, Stake};

	fn group_off(target: &str) -> (usize, usize, usize) {
		let mut off = 0usize;
		for &(name, r, c) in &OBS_GROUPS {
			if name == target {
				return (off, r, c);
			}
			off += r * c;
		}
		panic!("missing obs group {target}");
	}

	fn shop_game() -> Game {
		let mut g = Game::new_run("SHOPPV1", Back::Red, Stake::Gold);
		g.step(Action::SelectBlind).expect("select blind");
		g.round.chips = g.blind.chips;
		let mut first = crate::card::CardMask::EMPTY;
		first.insert(0);
		g.step(Action::Play(first)).expect("play 1 card");
		g.step(Action::CashOut).expect("cash out into shop");
		g.run.dollars = 50.0;
		g
	}

	#[test]
	fn obs_layout_offsets_9144() {
		assert_eq!(OBS_SIZE, 9487);
		assert_eq!(group_off("play_masks"), (8640, 12, 24));
		assert_eq!(group_off("shop_cap_ctx"), (8928, 1, 16));
		assert_eq!(group_off("shop_preview"), (8944, 8, 4));
		assert_eq!(group_off("voucher_preview"), (8976, 4, 4));
		assert_eq!(group_off("pack_preview"), (8992, 8, 4));
		assert_eq!(group_off("joker_preview"), (9024, 20, 4));
		assert_eq!(group_off("cons_preview"), (9104, 10, 4));
		assert_eq!(group_off("bosses_seen"), (9144, 1, 31));
		assert_eq!(group_off("shop_econ_ctx"), (9175, 1, 16));
		assert_eq!(group_off("shop_econ_items"), (9191, 8, 6));
		assert_eq!(group_off("booster_econ"), (9239, 4, 6));
		assert_eq!(group_off("joker_econ"), (9263, 20, 4));
	}

	#[test]
	fn shop_econ_encodes_interest_breaks_boosters_and_rentals() {
		let mut gs = shop_game();
		gs.run.dollars = 27.0;
		gs.run.interest_cap = 25.0;
		gs.shop.reroll_cost = 5.0;
		gs.inject(Inject::joker(Joker::Joker));
		gs.areas.jokers[0].ab.rental = true;
		gs.areas.jokers[0].core.sell_cost = 3.0;
		// Put a $5 joker in shop slot 0 (drops $27 -> $22, losing 1 interest bracket!)
		if !gs.areas.shop_jokers.is_empty() {
			match &mut gs.areas.shop_jokers[0] {
				AnyCard::Card(c) => {
					c.core.cost = 5.0;
					c.ab.rental = true;
				}
				AnyCard::Playing(c) => c.core.cost = 5.0,
			}
		}

		let mut env = BalEnv::new(BalConfig {
			hide_face_down: true,
			..BalConfig::default()
		});
		env.load_game(gs.clone(), false);
		let mut obs = vec![0.0f32; OBS_SIZE];
		let (mut sel, mut mask, mut sp, mut hc) =
			([0.0f32; SEL_F], [0u8; N_ACTIONS], [0i32; N_SEL_VERBS * 3], [0i32; HS_CTX]);
		env.write_all_obs(&mut obs, &mut sel, &mut mask, &mut sp, &mut hc);

		let ctx = &obs[9175..9191];
		assert_eq!(ctx[0], 1.0);
		assert!((ctx[2] - 1.0).abs() < 1e-5, "at $27 bracket should be 5/5=1.0");
		assert_eq!(ctx[4], 1.0, "$5 reroll drops $27 -> $22 -> breaks interest bracket");
		assert_eq!(ctx[5], 0.0, "$22 < $25 cap");
		assert!((ctx[13] - 0.2).abs() < 1e-5, "1 rental joker -> 1/5 = 0.2");

		if !gs.areas.shop_jokers.is_empty() {
			let s0 = &obs[9191..9197];
			assert_eq!(s0[0], 1.0);
			assert_eq!(s0[1], 1.0, "affordable");
			assert!((s0[3] - (-0.2)).abs() < 1e-5, "buying drops 1 bracket -> -1/5");
		}
		if !gs.areas.shop_boosters.is_empty() {
			let b0 = &obs[9239..9245];
			assert_eq!(b0[0], 1.0);
			assert_eq!(b0[1], 1.0, "booster affordable at $27");
		}
		let j0 = &obs[9263..9267];
		assert_eq!(j0[0], 1.0);
		assert!(j0[2] < -0.15, "owned rental non-econ joker net EV should be < -0.15, got {}", j0[2]);

		// Face-down joker zeros shop_econ under hide_face_down = true.
		gs.areas.jokers[0].core.face_down = true;
		env.load_game(gs, false);
		env.write_all_obs(&mut obs, &mut sel, &mut mask, &mut sp, &mut hc);
		assert!(obs[9175..9343].iter().all(|&v| v == 0.0));
	}

	#[test]
	fn shop_econ_preserves_net_ev_on_rental_and_perishable_jokers() {
		let mut gs = shop_game();
		// Deck with 5 twos so Mail-in Rebate matches cleanly if rank is set to Two.
		gs.round.mail_rank.rank = crate::data::Rank::Two;
		for pc in gs.areas.deck.iter_mut().take(5) {
			pc.rank = crate::data::Rank::Two;
		}
		gs.areas.jokers.clear();
		gs.inject(Inject::joker(Joker::Mail));
		gs.areas.jokers[0].ab.rental = true;
		gs.inject(Inject::joker(Joker::Joker));
		gs.areas.jokers[1].ab.rental = true;
		// Put Rental Mail-in Rebate in shop slot 0, Rental plain Joker in slot 1, Perishable Golden in slot 2.
		gs.areas.shop_jokers.clear();
		let mut s_mail = gs.areas.jokers[0].clone();
		s_mail.ab.rental = true;
		let mut s_joker = gs.areas.jokers[1].clone();
		s_joker.ab.rental = true;
		gs.inject(Inject::joker(Joker::Golden));
		let mut s_gold = gs.areas.jokers.pop().expect("golden joker");
		s_gold.ab.sticker = Some(crate::card::Sticker::Perishable { tally: 5.0 });
		gs.areas.shop_jokers.push(AnyCard::Card(s_mail));
		gs.areas.shop_jokers.push(AnyCard::Card(s_joker));
		gs.areas.shop_jokers.push(AnyCard::Card(s_gold));

		let mut env = BalEnv::new(BalConfig {
			hide_face_down: true,
			..BalConfig::default()
		});
		env.load_game(gs, false);
		let mut obs = vec![0.0f32; OBS_SIZE];
		let (mut sel, mut mask, mut sp, mut hc) =
			([0.0f32; SEL_F], [0u8; N_ACTIONS], [0i32; N_SEL_VERBS * 3], [0i32; HS_CTX]);
		env.write_all_obs(&mut obs, &mut sel, &mut mask, &mut sp, &mut hc);

		let s0 = &obs[9191..9197];
		let s1 = &obs[9197..9203];
		let s2 = &obs[9203..9209];
		let j0 = &obs[9263..9267];
		let j1 = &obs[9267..9271];
		assert!(s0[5] > 0.0, "Rental Mail-in Rebate shop EV should be > 0, got {}", s0[5]);
		assert!(j0[2] > 0.0, "Rental Mail-in Rebate owned EV should be > 0, got {}", j0[2]);
		assert!(s1[5] < -0.15, "Rental plain Joker shop EV should be < -0.15, got {}", s1[5]);
		assert!(j1[2] < -0.15, "Rental plain Joker owned EV should be < -0.15, got {}", j1[2]);
		assert!(s2[5] > 0.20, "Perishable Golden Joker shop EV should be > 0.20, got {}", s2[5]);
	}

	#[test]
	fn combat_and_face_down_joker_emit_exact_zeros() {
		let mut g = Game::new_run("CMBT001", Back::Red, Stake::Gold);
		g.step(Action::SelectBlind).expect("enter combat");
		assert_eq!(g.flow.state, State::SelectingHand);

		let mut env = BalEnv::new(BalConfig {
			hide_face_down: true,
			..BalConfig::default()
		});
		env.load_game(g, false);
		let mut obs = vec![0.0f32; OBS_SIZE];
		let (mut sel, mut mask, mut sp, mut hc) =
			([0.0f32; SEL_F], [0u8; N_ACTIONS], [0i32; N_SEL_VERBS * 3], [0i32; HS_CTX]);
		env.write_all_obs(&mut obs, &mut sel, &mut mask, &mut sp, &mut hc);
		assert!(obs[8928..9144].iter().all(|&v| v == 0.0));

		// Shop with face-down joker under hide_face_down = true must also emit zeros.
		let mut gs = shop_game();
		gs.inject(Inject::joker(Joker::Joker));
		gs.areas.jokers[0].core.face_down = true;
		env.load_game(gs, false);
		env.write_all_obs(&mut obs, &mut sel, &mut mask, &mut sp, &mut hc);
		assert!(obs[8928..9144].iter().all(|&v| v == 0.0));
	}

	#[test]
	fn shop_previews_match_item_deltas_cache_and_zero_peeking() {
		let mut gs = shop_game();
		gs.areas.shop_jokers.clear();
		gs.inject(Inject::joker(Joker::Cavendish));
		// Put a strong xMult shop card + a Planet in the shop and a joker in hand.
		let cav_card = gs.areas.jokers.pop().expect("injected joker");
		gs.areas.shop_jokers.push(AnyCard::Card(cav_card));
		gs.inject(Inject::Consumable {
			card: Consumable::Planet(Planet::Mars),
			edition: None,
		});
		gs.areas.jokers.clear();
		gs.inject(Inject::joker(Joker::Cavendish));
		gs.inject(Inject::joker(Joker::Joker));

		let mut env = BalEnv::new(BalConfig::default());
		env.load_game(gs.clone(), false);
		let mut obs = vec![0.0f32; OBS_SIZE];
		let (mut sel, mut mask, mut sp, mut hc) =
			([0.0f32; SEL_F], [0u8; N_ACTIONS], [0i32; N_SEL_VERBS * 3], [0i32; HS_CTX]);
		env.write_all_obs(&mut obs, &mut sel, &mut mask, &mut sp, &mut hc);

		assert!(obs[8928..9144].iter().all(|v| v.is_finite()));
		assert_eq!(obs[8928], 1.0, "has_preview should be 1.0 in shop");
		assert_eq!(obs[8928 + 15], 1.0, "xMult before +Mult should flag suboptimal order");
		// Shop slot 0 (Cavendish) should have positive gain and mark == 1.0.
		assert!(obs[8944] > 0.1, "Cavendish gain should be strongly positive, got {}", obs[8944]);
		assert_eq!(obs[8944 + 3], 1.0, "shop_preview mark must be 1.0");
		// Consumable slot 0 (Mars Planet) should have mark == 1.0.
		assert_eq!(obs[9104 + 3], 1.0, "cons_preview mark must be 1.0");
		// Owned joker sell preview (Cavendish) should reduce capacity (negative gain) & mark == 1.0.
		assert!(obs[9024] < 0.0, "Selling Cavendish should show negative gain, got {}", obs[9024]);
		assert_eq!(obs[9024 + 3], 1.0);

		// Zero-peeking invariance: reverse hidden draw deck and reseed RNG -> bit-identical shop previews.
		let mut gs_perm = gs.clone();
		gs_perm.areas.deck.reverse();
		gs_perm.rng.reseed("OTHER99");
		let mut env_perm = BalEnv::new(BalConfig::default());
		env_perm.load_game(gs_perm, false);
		let mut obs_perm = vec![0.0f32; OBS_SIZE];
		env_perm.write_all_obs(&mut obs_perm, &mut sel, &mut mask, &mut sp, &mut hc);
		assert_eq!(obs[8928..9144], obs_perm[8928..9144]);

		// Cache reuse across EndShop -> BlindSelect and REORDER_JOKERS, plus reorder_unneeded tracking.
		assert_eq!(env.preview_cache.len(), 1);
		let info_id = env.step_select(ACT_REORDER_JOKERS as i32, &[0, 1]);
		assert_eq!(info_id.illegal, 0);
		assert_eq!(info_id.reorder_unneeded, 1, "identity [0, 1] moved 0 jokers -> unneeded=1");
		env.write_all_obs(&mut obs, &mut sel, &mut mask, &mut sp, &mut hc);
		assert!(env.preview_cache.len() <= PREVIEW_CACHE);
		assert_eq!(env.preview_cache.len(), 1, "REORDER_JOKERS hits same BuildPreview cache entry");

		let info_end = env.step_select(ACT_END_SHOP as i32, &[]);
		assert_eq!(info_end.illegal, 0);
		env.write_all_obs(&mut obs, &mut sel, &mut mask, &mut sp, &mut hc);
		assert_eq!(obs[8928], 1.0, "BlindSelect must emit shop_cap_ctx");
		assert_eq!(env.preview_cache.len(), 1, "EndShop -> BlindSelect hits same BuildPreview cache entry");

		// Reorder [1, 0] with Blueprint in BlindSelect (order matters & moves a joker -> reorder_unneeded = 0).
		gs.areas.jokers.clear();
		gs.inject(Inject::joker(Joker::Blueprint));
		gs.inject(Inject::joker(Joker::Cavendish));
		env.load_game(gs, false);
		env.step_select(ACT_END_SHOP as i32, &[]);
		let info_id2 = env.step_select(ACT_REORDER_JOKERS as i32, &[0, 1]);
		assert_eq!(info_id2.reorder_unneeded, 1, "identity [0, 1] with Blueprint moved 0 jokers -> unneeded=1");
		// Fresh BlindSelect with Blueprint + Cavendish to verify actual [1, 0] swap reports reorder_unneeded = 0:
		let mut gb = shop_game();
		gb.inject(Inject::joker(Joker::Blueprint));
		gb.inject(Inject::joker(Joker::Cavendish));
		gb.step(Action::EndShop).expect("enter blind select");
		let mut env_b = BalEnv::new(BalConfig {
			reorder_mask: true,
			..BalConfig::default()
		});
		env_b.load_game(gb, false);
		let info_swap = env_b.step_select(ACT_REORDER_JOKERS as i32, &[1, 0]);
		assert_eq!(info_swap.illegal, 0);
		assert_eq!(info_swap.reorder_unneeded, 0, "actual swap [1, 0] with Blueprint -> unneeded=0");
	}

	#[test]
	fn certificate_copier_and_brainstorm_scoring_suboptimal_checks() {
		let mut gs = shop_game();
		gs.areas.jokers.clear();
		gs.inject(Inject::joker(Joker::Blueprint));
		gs.inject(Inject::joker(Joker::Joker));
		gs.inject(Inject::joker(Joker::Certificate));
		gs.step(Action::EndShop).expect("enter blind select");
		assert_eq!(super::structural_order_suboptimal(&gs), 1.0, "Blueprint not copying Certificate at BlindSelect");

		// Move Blueprint immediately left of Certificate.
		gs.areas.jokers.swap(0, 1);
		assert_eq!(super::structural_order_suboptimal(&gs), 0.0, "Blueprint copying Certificate at BlindSelect");

		// Brainstorm copying non-scoring Joker while Cavendish exists elsewhere.
		gs.areas.jokers.clear();
		gs.inject(Inject::joker(Joker::Golden));
		gs.inject(Inject::joker(Joker::Cavendish));
		gs.inject(Inject::joker(Joker::Brainstorm));
		assert_eq!(super::structural_order_suboptimal(&gs), 1.0, "Brainstorm copying Golden instead of Cavendish");
		gs.areas.jokers.swap(0, 1);
		assert_eq!(super::structural_order_suboptimal(&gs), 0.0, "Brainstorm copying Cavendish");
	}

	#[test]
	fn luchador_active_boss_indicator_in_selecting_hand() {
		let mut g = Game::new_run("LUCH001", Back::Red, Stake::Gold);
		g.inject(Inject::joker(Joker::Joker));
		g.inject(Inject::joker(Joker::Luchador));
		// Skip Small and Big to reach the Boss Blind.
		g.step(Action::SkipBlind).expect("skip small");
		g.step(Action::SkipBlind).expect("skip big");
		g.step(Action::SelectBlind).expect("select boss");
		assert_eq!(g.flow.state, State::SelectingHand);
		assert!(g.blind.is_boss() && !g.blind.disabled);

		let mut out = [0.0f32; super::SHOP_ECON_TOTAL_F];
		super::write_shop_econ(&g, true, &mut out);
		assert!(out[..super::SHOP_ECON_CTX_F].iter().all(|&v| v == 0.0), "shop_econ_ctx stays zero");
		assert!(out[88..92].iter().all(|&v| v == 0.0), "non-Luchador slot stays zero");
		assert_eq!(&out[92..96], &[1.0, 0.0, 0.0, 1.0], "Luchador signals active boss sell");

		// Once boss is disabled, indicator clears to exact zeros.
		g.blind.disabled = true;
		super::write_shop_econ(&g, true, &mut out);
		assert!(out.iter().all(|&v| v == 0.0), "disabled boss clears Luchador indicator");

		// On a non-boss blind, indicator stays exact zeros.
		let mut g_sm = Game::new_run("LUCH002", Back::Red, Stake::Gold);
		g_sm.inject(Inject::joker(Joker::Luchador));
		g_sm.step(Action::SelectBlind).expect("select small");
		assert!(!g_sm.blind.is_boss());
		super::write_shop_econ(&g_sm, true, &mut out);
		assert!(out.iter().all(|&v| v == 0.0), "non-boss blind leaves Luchador indicator zero");
	}

	#[test]
	fn ceremonial_dagger_carry_protection_and_fodder_check() {
		let mut gs = shop_game();
		gs.areas.jokers.clear();
		gs.inject(Inject::joker(Joker::Ceremonial));
		gs.inject(Inject::joker(Joker::Cavendish)); // xMult carry right of Dagger
		gs.step(Action::EndShop).expect("enter blind select");
		assert_eq!(super::structural_order_suboptimal(&gs), 1.0, "Dagger about to slice Cavendish must flag suboptimal");

		// Move Cavendish left of Dagger -> safe!
		gs.areas.jokers.swap(0, 1);
		assert_eq!(super::structural_order_suboptimal(&gs), 0.0, "Dagger rightmost with no fodder is safe");

		// Add cheap non-eternal fodder left of Dagger -> should flag to feed fodder.
		gs.inject(Inject::joker(Joker::Joker));
		gs.areas.jokers[2].core.sell_cost = 2.0;
		gs.areas.jokers.swap(1, 2); // [Cavendish, Joker($2), Dagger]
		assert_eq!(super::structural_order_suboptimal(&gs), 1.0, "Available $2 fodder not right of Dagger must flag");
		gs.areas.jokers.swap(1, 2); // [Cavendish, Dagger, Joker($2)]
		assert_eq!(super::structural_order_suboptimal(&gs), 0.0, "Fodder right of Dagger is optimal");
	}
}
