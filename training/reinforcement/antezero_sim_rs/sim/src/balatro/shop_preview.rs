//! Shop, Pack, and BlindSelect capacity and item-delta preview encoding (`Stage A`).
//!
//! Wraps [`crate::obs::build_preview`] and [`BuildPreview::item_feats`] into
//! fixed-size observation groups appended after `play_masks` (`OBS_SIZE = 9144`),
//! keeping offsets `0..8928` unchanged while strictly enforcing zero-peeking and
//! `hide_face_down` hygiene.

use super::obs::{MAX_CONS, MAX_JOKERS, MAX_PACK, MAX_SHOP, MAX_VOUCH};
use crate::card::CardLike;
use crate::data::{Edition, Joker};
use crate::game::Game;
use crate::joker::{Op, Pass, Special, order_role};
use crate::num;
use crate::obs::{BuildPreview, ItemZone, PREVIEW_TOK, build_preview};

/// Number of global shop/blind capacity context features in `shop_cap_ctx`.
pub const SHOP_CAP_CTX_F: usize = 16;
/// Columns per item slot preview (`[gain, ratio, p_clear, mark]`).
pub const ITEM_PREVIEW_F: usize = PREVIEW_TOK;

/// Detects obvious sub-optimal joker ordering in O(nj) without breaking `BuildPreview` caching:
/// an additive `+Mult` / Holographic joker sitting right of a multiplicative `xMult` / Polychrome
/// joker, or `Blueprint` in the rightmost slot / `Brainstorm` copying a non-additive/mult slot at slot 0.
fn structural_order_suboptimal(g: &Game) -> f32 {
	let jokers = &g.areas.jokers;
	if jokers.len() < 2 {
		return 0.0;
	}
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
			continue;
		}
		let is_mul = c.core.edition == Some(Edition::Polychrome)
			|| matches!(role.mult, Some((Pass::Main, Op::Mul)));
		let is_add = !is_mul
			&& (c.core.edition == Some(Edition::Holo)
				|| matches!(role.mult, Some((Pass::Main, Op::Add))));
		if seen_mul && is_add {
			return 1.0;
		}
		if is_mul {
			seen_mul = true;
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
		assert_eq!(OBS_SIZE, 9144);
		assert_eq!(group_off("play_masks"), (8640, 12, 24));
		assert_eq!(group_off("shop_cap_ctx"), (8928, 1, 16));
		assert_eq!(group_off("shop_preview"), (8944, 8, 4));
		assert_eq!(group_off("voucher_preview"), (8976, 4, 4));
		assert_eq!(group_off("pack_preview"), (8992, 8, 4));
		assert_eq!(group_off("joker_preview"), (9024, 20, 4));
		assert_eq!(group_off("cons_preview"), (9104, 10, 4));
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
}
