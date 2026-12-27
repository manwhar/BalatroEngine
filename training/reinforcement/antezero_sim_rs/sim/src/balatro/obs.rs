//! `RLBalatro`'s observation (`OBS_SIZE = 9144` floats, `SEL_F = 44` floats,
//! `HS_CTX = 32` ints), extended with `deck_stats` (`2 × 103`), `macro_ctx` (`1 × 24`),
//! `play_preview` (`12 × 8`), `tactical_ctx` (`1 × 32`), `play_masks` (`12 × 24`),
//! `shop_cap_ctx` (`1 × 16`), and per-zone item previews (`shop`/`voucher`/`pack`/`joker`/`cons`).

use std::cmp::Ordering;

use super::discard_preview::{
	DISCARD_CARD_F, DISCARD_CTX_F, RUN_HISTORY_F, write_discard_preview, write_run_history_ctx,
};
use super::hand_eval::{CoreCtx, HS_CTX, MAX_HAND};
use super::ids::{
	CARD_BACK_CENTER_F, N_JOKER_KEYS, N_VOUCHER_KEYS, back_id, blind_id, card_extras, center_id,
	joker_live, tag_id, voucher_alpha,
};
use super::macro_ctx::{MACRO_CTX_F, write_macro_ctx};
use super::shop_preview::{
	BOOSTER_ECON_F, ITEM_PREVIEW_F, JOKER_ECON_F, SHOP_CAP_CTX_F, SHOP_ECON_CTX_F,
	SHOP_ECON_ITEM_F, SHOP_ECON_TOTAL_F, write_shop_econ, write_shop_previews,
};
use super::tactical_preview::{
	N_HAND_TYPES, PLAY_MASKS_F, PLAY_PREVIEW_F, TACTICAL_CTX_F, write_tactical_preview_with_core,
};
use crate::card::{AnyCard, Card, Kind, PlayingCard, SuitTest};
use crate::data::{ALL_BLINDS, ALL_VOUCHERS, BlindKind, Center, Edition, Enhancement, HandType, Joker, Suit};
use crate::game::{BlindSlot, Game, State};
use crate::num;
use crate::obs::{BuildPreview, unseen_pool};
use crate::round::blind_amount;

pub(super) const MAX_JOKERS: usize = 20;
pub(super) const MAX_CONS: usize = 10;
pub(super) const MAX_SHOP: usize = 8;
pub(super) const MAX_VOUCH: usize = 4;
pub(super) const MAX_BOOST: usize = 4;
pub(super) const MAX_PACK: usize = 8;
const MAX_DECK: usize = 120;
const MAX_TAGS: usize = 12;

const SCALAR_F: usize = 48;
const HAND_LEVEL_F: usize = 5;
const CARD_F: usize = 39;
const TAG_F: usize = 2;
const HAND_TARGET_F: usize = 14;
const BOUNTY_F: usize = 19;
const TARGET_F: usize = N_JOKER_KEYS + 3;
/// The round context: the last hand (its score, chips and mult as
/// `ln(1 + x)`, its score over the blind's chips as `ln(1 + score) -
/// ln(chips)`, and its poker hand), the hands played and forbidden, the
/// blinds, the vouchers, then the episode's best hand score so far,
/// `ln(1 + best)`, which only `reward_best_score` writes (0 otherwise).
const ROUND_CTX_F: usize = 46 + N_VOUCHER_KEYS + 1;
/// Full-deck and remaining-deck summary statistics (`2 × 103` floats).
pub const DECK_STATS_F: usize = 103;
/// Binary indicators for every boss blind already seen in the current run (`1 × 31` floats).
pub const BOSSES_SEEN_F: usize = 31;
/// The length of the selection observation: `RLBalatro`'s preview of the
/// hand cards toggled into the selection.
///
/// This environment takes the cards together with the action, so no card is
/// ever selected and only entry 7 is written: the chips the blind still
/// needs. The other entries are always 0.
pub const SEL_F: usize = 8 + 12 + MAX_HAND;

/// The groups of the observation in order, as `(name, rows, columns)`. A
/// group takes `rows * columns` floats, row after row.
///
/// The layout is `RLBalatro`'s, so that a policy made for it reads this
/// observation. Four groups belong to training curricula of that environment
/// that this one does not have, and are always 0: `stickers` (jokers marked
/// from outside the game), `hand_target` (a poker hand to build for),
/// `bounty` (a kind of card to collect) and `target` (a joker to use). For
/// the same reason columns 20 (stickered) and 21 (the target joker) of a
/// card row are always 0. Column 8 of a card row (selected) and scalar 25
/// (cards selected) are 0 because no card is ever selected, see [`SEL_F`];
/// scalar 32 (play blocked) is only set between the events of a draw, and
/// scalar 46 (inflation) only in challenge runs, which are not simulated.
pub const OBS_GROUPS: [(&str, usize, usize); 37] = [
	("scalars", 1, SCALAR_F),
	("hand_levels", 12, HAND_LEVEL_F),
	("hand", MAX_HAND, CARD_F),
	("jokers", MAX_JOKERS, CARD_F),
	("consumables", MAX_CONS, CARD_F),
	("shop", MAX_SHOP, CARD_F),
	("vouchers", MAX_VOUCH, CARD_F),
	("boosters", MAX_BOOST, CARD_F),
	("pack", MAX_PACK, CARD_F),
	("deck", MAX_DECK, CARD_F),
	("tags", MAX_TAGS, TAG_F),
	("counts", 1, 10),
	("blind_tags", 1, 3),
	("stickers", 1, N_JOKER_KEYS),
	("hand_target", 1, HAND_TARGET_F),
	("bounty", 1, BOUNTY_F),
	("target", 1, TARGET_F),
	("round_ctx", 1, ROUND_CTX_F),
	("deck_stats", 2, DECK_STATS_F),
	("macro_ctx", 1, MACRO_CTX_F),
	("play_preview", N_HAND_TYPES, PLAY_PREVIEW_F),
	("tactical_ctx", 1, TACTICAL_CTX_F),
	("play_masks", N_HAND_TYPES, PLAY_MASKS_F),
	("shop_cap_ctx", 1, SHOP_CAP_CTX_F),
	("shop_preview", MAX_SHOP, ITEM_PREVIEW_F),
	("voucher_preview", MAX_VOUCH, ITEM_PREVIEW_F),
	("pack_preview", MAX_PACK, ITEM_PREVIEW_F),
	("joker_preview", MAX_JOKERS, ITEM_PREVIEW_F),
	("cons_preview", MAX_CONS, ITEM_PREVIEW_F),
	("bosses_seen", 1, BOSSES_SEEN_F),
	("shop_econ_ctx", 1, SHOP_ECON_CTX_F),
	("shop_econ_items", MAX_SHOP, SHOP_ECON_ITEM_F),
	("booster_econ", MAX_BOOST, BOOSTER_ECON_F),
	("joker_econ", MAX_JOKERS, JOKER_ECON_F),
	("discard_preview", 1, DISCARD_CTX_F),
	("discard_card_ev", MAX_HAND, DISCARD_CARD_F),
	("run_history_ctx", 1, RUN_HISTORY_F),
];

/// The length of the observation: the sum of [`OBS_GROUPS`].
pub const OBS_SIZE: usize = {
	let mut total = 0;
	let mut i = 0;
	while i < OBS_GROUPS.len() {
		total += OBS_GROUPS[i].1 * OBS_GROUPS[i].2;
		i += 1;
	}
	total
};
const _: () = assert!(OBS_SIZE == 9487);

#[derive(Clone, Copy, PartialEq, Eq)]
enum PlayingZone {
	HandOrShop,
	Deck,
	Pack,
}

#[derive(Clone, Copy)]
struct ObsCtx {
	hide: bool,
	pareidolia: bool,
	smeared: bool,
	idol: bool,
	mail: bool,
	ancient: bool,
	castle: bool,
	idol_id: u8,
	idol_suit: Suit,
	mail_id: u8,
	ancient_suit: Suit,
	castle_suit: Suit,
}

/// What the card rows read of the jokers. With `hide`, a face-down joker
/// only counts if it is a Smeared Joker or a Pareidolia that is not debuffed:
/// the game's deck view counts the cards of each suit and the face cards
/// with them whichever side the joker lies on.
fn obs_ctx(g: &Game, hide: bool) -> ObsCtx {
	let (mut pareidolia, mut smeared, mut idol, mut mail, mut ancient, mut castle) =
		(false, false, false, false, false, false);
	let shown = |c: &&Card| {
		!(hide && c.core.face_down)
			|| c.is_active_joker(Joker::Smeared)
			|| c.is_active_joker(Joker::Pareidolia)
	};
	for c in g.areas.jokers.iter().filter(shown) {
		match c.kind {
			Kind::Joker(Joker::Pareidolia) => pareidolia = true,
			Kind::Joker(Joker::Smeared) => smeared = true,
			Kind::Joker(Joker::Idol) => idol = true,
			Kind::Joker(Joker::Mail) => mail = true,
			Kind::Joker(Joker::Ancient) => ancient = true,
			Kind::Joker(Joker::Castle) => castle = true,
			_ => {}
		}
	}
	ObsCtx {
		hide,
		pareidolia,
		smeared,
		idol,
		mail,
		ancient,
		castle,
		idol_id: g.round.idol_card.id.unwrap_or(g.round.idol_card.rank).id(),
		idol_suit: g.round.idol_card.suit,
		mail_id: g.round.mail_rank.id.unwrap_or(g.round.mail_rank.rank).id(),
		ancient_suit: g.round.ancient_suit,
		castle_suit: g.round.castle_suit,
	}
}

fn playing_card_features(c: &PlayingCard, f: &mut [f32], x: &ObsCtx, zone: PlayingZone) {
	let is_deck = zone == PlayingZone::Deck;
	let pack_area = zone == PlayingZone::Pack;
	if x.hide && c.core.face_down && !is_deck {
		f[0] = 1.0;
		f[1] = CARD_BACK_CENTER_F;
		f[7] = 1.0;
		return;
	}
	let cid = center_id(c.center());
	f[0] = 1.0;
	f[1] = f32::from(cid + 1);
	f[2] = f32::from(c.rank.id());
	f[3] = f32::from(c.suit as u8 + 1);
	f[4] = f32::from(Edition::id(c.core.edition));
	f[5] = f32::from(c.seal.map_or(0, |s| s as u8 + 1));
	f[6] = if c.core.debuff && !pack_area {
		1.0
	} else {
		0.0
	};
	f[7] = if c.core.face_down && !is_deck {
		1.0
	} else {
		0.0
	};
	f[9] = if is_deck { 1.0 } else { num::feat(c.core.cost) };
	f[10] = if is_deck {
		1.0
	} else {
		num::feat(c.core.sell_cost)
	};
	f[14] = num::feat(c.enhancement.mult());
	f[15] = num::feat(c.enhancement.x_mult());
	f[16] = num::feat(c.rank.nominal() + c.enhancement.bonus() + c.perma_bonus);
	if c.enhancement == Enhancement::Glass {
		f[17] = 4.0;
	}
	f[19] = num::feat(f64::from(c.times_played));
	f[20] = if c.played_this_ante { 1.0 } else { 0.0 };
	let stone = c.is_stone();
	let ranked = !stone || c.vampired;
	let id = if ranked { c.rank.id() } else { 0 };
	f[24] = if !c.core.debuff && (matches!(id, 11..=13) || x.pareidolia) {
		1.0
	} else {
		0.0
	};
	let mut su = [false; 4];
	for (q, s) in Suit::ALL.into_iter().enumerate() {
		su[q] = c.is_suit(s, SuitTest::Scoring, x.smeared);
		f[25 + q] = if su[q] { 1.0 } else { 0.0 };
	}
	f[29] = if ranked { 1.0 } else { 0.0 };
	f[30] = if c.forced.is_locked() { 1.0 } else { 0.0 };
	let live = !c.core.debuff;
	f[31] = if live && matches!(id, 14 | 2 | 3 | 5 | 8) {
		1.0
	} else {
		0.0
	};
	f[32] = if live && (2..=10).contains(&id) && id % 2 == 0 {
		1.0
	} else {
		0.0
	};
	f[33] = if live && (id == 14 || ((3..=9).contains(&id) && id % 2 == 1)) {
		1.0
	} else {
		0.0
	};
	f[34] = if live && (2..=5).contains(&id) {
		1.0
	} else {
		0.0
	};
	f[35] = if live && x.idol && id == x.idol_id && su[x.idol_suit as usize] {
		1.0
	} else {
		0.0
	};
	f[36] = if live && x.mail && id == x.mail_id {
		1.0
	} else {
		0.0
	};
	f[37] = if live && x.ancient && su[x.ancient_suit as usize] {
		1.0
	} else {
		0.0
	};
	f[38] = if live && x.castle && su[x.castle_suit as usize] {
		1.0
	} else {
		0.0
	};
}

fn non_playing_card_features(g: &Game, c: &Card, f: &mut [f32], x: &ObsCtx) {
	if x.hide && c.core.face_down {
		f[0] = 1.0;
		f[1] = CARD_BACK_CENTER_F;
		f[7] = 1.0;
		return;
	}
	let cid = center_id(c.center());
	f[0] = 1.0;
	f[1] = f32::from(cid + 1);
	f[4] = f32::from(Edition::id(c.core.edition));
	f[6] = if c.core.debuff { 1.0 } else { 0.0 };
	f[7] = if c.core.face_down { 1.0 } else { 0.0 };
	f[9] = num::feat(c.core.cost);
	f[10] = num::feat(c.core.sell_cost);
	f[11] = if c.ab.eternal() { 1.0 } else { 0.0 };
	f[12] = if c.ab.perishable() {
		num::feat(c.ab.perish_tally() + 1.0)
	} else {
		0.0
	};
	f[13] = if c.ab.rental { 1.0 } else { 0.0 };
	f[14] = num::feat(c.ab.mult);
	f[15] = num::feat(c.ab.x_mult);
	let (e0, e1) = card_extras(g, c);
	f[17] = e0;
	f[18] = e1;
	if let Kind::Joker(j) = c.kind {
		match j {
			Joker::Mail => f[2] = f32::from(x.mail_id),
			Joker::Idol => {
				f[2] = f32::from(x.idol_id);
				f[3] = f32::from(x.idol_suit as u8 + 1);
			}
			Joker::Ancient => f[3] = f32::from(x.ancient_suit as u8 + 1),
			Joker::Castle => f[3] = f32::from(x.castle_suit as u8 + 1),
			_ => {}
		}
		let (jv, jc) = joker_live(g, c);
		f[22] = jv;
		f[23] = jc;
	}
}

fn write_scalars(g: &Game, s: &mut [f32]) {
	const STATES: [State; 10] = [
		State::BlindSelect,
		State::SelectingHand,
		State::RoundEval,
		State::Shop,
		State::TarotPack,
		State::PlanetPack,
		State::SpectralPack,
		State::StandardPack,
		State::BuffoonPack,
		State::GameOver,
	];
	for (i, &st) in STATES.iter().enumerate() {
		s[i] = if g.flow.state == st { 1.0 } else { 0.0 };
	}
	s[10] = num::feat(f64::from(g.run.ante));
	s[11] = num::feat(f64::from(g.run.round));
	s[12] = num::feat(g.run.dollars);
	s[13] = num::feat(g.round.hands_left);
	s[14] = num::feat(g.round.discards_left);
	s[15] = num::feat(g.round.chips);
	s[16] = num::feat(g.blind.chips);
	s[17] = g.blind.kind.map_or(0.0, |k| f32::from(blind_id(k) + 1));
	s[18] = if g.blind.is_boss() { 1.0 } else { 0.0 };
	s[19] = if g.blind.disabled { 1.0 } else { 0.0 };
	s[20] = num::feat(g.areas.hand.limit.limit);
	s[21] = num::feat(g.areas.limits.jokers.limit);
	s[22] = num::feat(g.areas.limits.consumables.limit);
	s[23] = num::feat(g.shop.reroll_cost);
	s[24] = num::feat(g.run.interest_cap);
	let next_base = blind_amount(g.run.ante + 1, g.setup.modifiers.scaling);
	let ante_scale = g.setup.starting_params.ante_scaling;
	let next_boss = (next_base * 2.0 * ante_scale).max(0.0);
	let next_small = (next_base * BlindKind::Small.def().mult * ante_scale).max(0.0);
	s[25] = if next_boss.is_finite() {
		num::feat(next_boss.ln_1p())
	} else {
		0.0
	};
	s[26] = g
		.blind_select
		.on_deck
		.map_or(0.0, |b| f32::from(b as u8 + 1));
	s[27] = f32::from(blind_id(g.blind_select.boss) + 1);
	s[28] = num::feat(num::float(g.areas.deck.len()));
	s[29] = num::feat(num::float(g.areas.playing_card_count()));
	s[30] = g.pack.choices.map_or(0.0, f32::from);
	s[31] = num::feat(g.run.bankrupt_at);
	s[32] = if next_small.is_finite() {
		num::feat(next_small.ln_1p())
	} else {
		0.0
	};
	s[33] = num::feat(g.run.skips);
	s[34] = num::feat(g.round.hands_played);
	s[35] = num::feat(g.round.discards_used);
	s[36] = num::feat(g.run.probabilities);
	s[37] = f32::from(u8::from(g.setup.stake));
	s[38] = f32::from(back_id(g.setup.back) + 1);
	s[39] = num::feat(g.shop.free_rerolls);
	s[40] = num::feat(g.shop.discount_percent);
	s[41] = num::feat(g.run.interest_amount);
	s[42] = f32::from(g.round.most_played_hand as u8);
	s[43] = g
		.shop
		.voucher
		.filter(|_| g.shop.voucher_seen)
		.map_or(0.0, |v| f32::from(center_id(Center::Voucher(v)) + 1));
	s[44] = num::feat(g.run.hands_played);
	s[45] = if g.run.won { 1.0 } else { 0.0 };
	s[46] = 0.0;
	s[47] = num::feat(g.blind.mult);
}

/// `x` clamped to `[0, f64::MAX]`, NaN as 0.
fn finite(x: f64) -> f64 {
	if x.is_nan() {
		0.0
	} else {
		x.clamp(0.0, f64::MAX)
	}
}

fn write_round_ctx(g: &Game, p: &mut [f32]) {
	if let Some(lh) = g.history.last_hand_played {
		// A score past f64 is infinite (the game's "naneinf"); it shows as the
		// largest f64, so the log features stay finite (ln(f64::MAX) = 709.8).
		let score = finite(g.run.last_hand_score.floor());
		p[0] = num::feat(score.ln_1p());
		p[1] = num::feat(finite(g.run.last_hand_chips).ln_1p());
		p[2] = num::feat(finite(g.run.last_hand_mult).ln_1p());
		let den = if g.blind.chips > 0.0 {
			g.blind.chips
		} else {
			g.run.last_hand_blind
		};
		// The last hand's score against the blind's chips as a log ratio,
		// ln(1 + score) - ln(chips): 0 near a hand that just reaches the blind,
		// negative below it. (The plain ratio overflowed f32 to inf in endless
		// games, which ended training runs with a CUDA assert in sampling.)
		if den > 0.0 {
			p[3] = num::feat((score + 1.0).ln() - finite(den).ln());
		}
		p[4 + lh as usize] = 1.0;
	}
	let eye = g.blind.active(BlindKind::Eye);
	let mouth = g.blind.active(BlindKind::Mouth);
	for h in HandType::ALL {
		let k = h as usize;
		p[16 + k] = num::feat(g.hands[h].played_this_round);
		let forbid = (eye && g.blind.eye_hands.contains(h))
			|| (mouth && g.blind.only_hand.is_some_and(|only| only != h));
		p[28 + k] = if forbid { 1.0 } else { 0.0 };
	}
	let base = blind_amount(g.run.ante, g.setup.modifiers.scaling);
	let scale = g.setup.starting_params.ante_scaling;
	for (t, slot) in BlindSlot::ALL.into_iter().enumerate() {
		let bk = g.blind_select.kind(slot);
		let bd = bk.def();
		p[40 + t] = num::feat((base * bd.mult * scale).max(0.0).ln_1p());
		p[43 + t] = if g.setup.modifiers.no_blind_reward[slot] {
			0.0
		} else {
			num::feat(f64::from(bd.dollars))
		};
	}
	for v in ALL_VOUCHERS {
		if g.history.used_vouchers.contains(v) {
			p[46 + voucher_alpha(v)] = 1.0;
		}
	}
}

/// Writes the observation of `g` to the first [`OBS_SIZE`] floats of `out`.
/// With `hide_face_down`, a card that lies face down in the hand or among the
/// jokers shows only that it is there.
/// `best_score` is the episode's best hand score, written as the last float
/// with `reward_best_score` and left at 0 without.
#[cfg(test)]
pub(super) fn write_obs(
	g: &mut Game, hide_face_down: bool, best_score: Option<f64>, jokers_reordered: bool,
	out: &mut [f32],
) {
	let mut tmp = Vec::new();
	write_obs_with_cache(g, hide_face_down, best_score, jokers_reordered, 0, 0, None, &mut tmp, out);
}

pub(super) fn write_obs_with_cache(
	g: &mut Game, hide_face_down: bool, best_score: Option<f64>, jokers_reordered: bool,
	joker_triggerable: u32, joker_filter_active: u32, filtered_core: Option<&CoreCtx>,
	preview_cache: &mut Vec<BuildPreview>, out: &mut [f32],
) {
	g.update_derived();
	out[..OBS_SIZE].fill(0.0);
	let mut off = 0usize;
	write_scalars(g, &mut out[off..off + SCALAR_F]);
	off += SCALAR_F;

	let ox = obs_ctx(g, hide_face_down);
	let mut ox_open = ox;
	ox_open.hide = false;

	for h in HandType::ALL {
		let hl = &g.hands[h];
		let p = &mut out[off..off + HAND_LEVEL_F];
		p[0] = num::feat(hl.level);
		p[1] = num::feat(hl.chips);
		p[2] = num::feat(hl.mult);
		p[3] = num::feat(hl.played);
		p[4] = if hl.visible { 1.0 } else { 0.0 };
		off += HAND_LEVEL_F;
	}

	let mut counts = [0usize; 10];
	off += write_active_areas(
		g,
		&ox,
		&ox_open,
		joker_triggerable,
		joker_filter_active,
		&mut counts,
		&mut out[off..],
	);
	counts[7] = write_deck(g, &ox, &ox_open, &mut out[off..off + MAX_DECK * CARD_F]);
	off += MAX_DECK * CARD_F;

	let tail_len =
		MAX_TAGS * TAG_F + 10 + 3 + N_JOKER_KEYS + HAND_TARGET_F + BOUNTY_F + TARGET_F + ROUND_CTX_F;
	let stats_off = off + tail_len;
	let macro_off = stats_off + 2 * DECK_STATS_F;
	let preview_off = macro_off + MACRO_CTX_F;
	let tactical_off = preview_off + N_HAND_TYPES * PLAY_PREVIEW_F;
	let masks_off = tactical_off + TACTICAL_CTX_F;
	let shop_pv_off = masks_off + N_HAND_TYPES * PLAY_MASKS_F;

	write_tail(g, &mut counts, &mut out[off..stats_off]);
	if let Some(best) = best_score {
		out[stats_off - 1] = num::feat(best.max(0.0).ln_1p());
	}
	write_deck_stats(g, &ox, &mut out[stats_off..macro_off]);
	write_macro_ctx(
		g,
		jokers_reordered,
		ox.pareidolia,
		ox.smeared,
		&mut out[macro_off..preview_off],
	);
	let (play_out, rest) = out[preview_off..shop_pv_off].split_at_mut(tactical_off - preview_off);
	let (ctx_out, masks_out) = rest.split_at_mut(masks_off - tactical_off);
	write_tactical_preview_with_core(g, ox.hide, filtered_core, play_out, ctx_out, masks_out);
	let tier2_tail = DISCARD_CTX_F + MAX_HAND * DISCARD_CARD_F + RUN_HISTORY_F;
	let bosses_off = OBS_SIZE - tier2_tail - SHOP_ECON_TOTAL_F - BOSSES_SEEN_F;
	let econ_off = bosses_off + BOSSES_SEEN_F;
	let disc_ctx_off = econ_off + SHOP_ECON_TOTAL_F;
	let run_hist_off = disc_ctx_off + DISCARD_CTX_F + MAX_HAND * DISCARD_CARD_F;
	write_shop_previews(g, ox.hide, preview_cache, &mut out[shop_pv_off..bosses_off]);
	write_bosses_seen(g, &mut out[bosses_off..econ_off]);
	write_shop_econ(g, ox.hide, &mut out[econ_off..disc_ctx_off]);
	let (disc_ctx_out, disc_card_out) = out[disc_ctx_off..run_hist_off].split_at_mut(DISCARD_CTX_F);
	write_discard_preview(g, ox.hide, disc_ctx_out, disc_card_out);
	write_run_history_ctx(g, &mut out[run_hist_off..OBS_SIZE]);
}

/// Writes binary `1.0` flags for every boss blind already seen in the current run.
fn write_bosses_seen(g: &Game, out: &mut [f32]) {
	out.fill(0.0);
	for b in ALL_BLINDS {
		if g.blind_select.bosses_used[b] > 0 {
			let idx = usize::from(blind_id(b));
			if idx < out.len() {
				out[idx] = 1.0;
			}
		}
	}
}

/// Writes the two `deck_stats` rows (`full` owned deck, then `remaining` unseen/draw pile).
fn write_deck_stats(g: &Game, ox: &ObsCtx, out: &mut [f32]) {
	let a = &g.areas;
	let (full, rest) = out.split_at_mut(DECK_STATS_F);
	deck_stats_row(
		a.deck
			.iter()
			.chain(&a.hand.cards)
			.chain(&a.play)
			.chain(&a.discard),
		full,
	);
	if ox.hide {
		deck_stats_row(unseen_pool(a), rest);
	} else {
		deck_stats_row(a.deck.iter(), rest);
	}
}

fn deck_stats_row<'a>(cards: impl Iterator<Item = &'a PlayingCard>, out: &mut [f32]) {
	let mut f = [0.0f64; DECK_STATS_F];
	for c in cards {
		let enh = c.enhancement as usize;
		let suit = c.suit as usize;
		f[0] += 1.0;
		if !c.is_stone() {
			f[1 + suit * 13 + usize::from(c.rank.id() - 2)] += 1.0;
			if matches!(c.rank.id(), 11..=13) {
				f[102] += 1.0;
			}
		}
		f[53 + enh] += 1.0;
		f[62 + usize::from(Edition::id(c.core.edition))] += 1.0;
		f[67 + c.seal.map_or(0, |s| s as usize + 1)] += 1.0;
		if enh != Enhancement::Base as usize && enh != Enhancement::Stone as usize {
			let e = if enh > Enhancement::Stone as usize {
				enh - 2
			} else {
				enh - 1
			};
			f[72 + e * 4 + suit] += 1.0;
		}
		f[100] += c.rank.nominal() + c.enhancement.bonus() + c.perma_bonus;
		f[101] += c.perma_bonus;
	}
	for (o, x) in out.iter_mut().zip(f) {
		*o = num::feat(x);
	}
}

fn write_active_areas(
	g: &Game, ox: &ObsCtx, ox_open: &ObsCtx, joker_triggerable: u32, joker_filter_active: u32,
	counts: &mut [usize; 10], out: &mut [f32],
) -> usize {
	let mut off = 0usize;
	counts[0] = g.areas.hand.cards.len().min(MAX_HAND);
	for (i, c) in g.areas.hand.cards.iter().take(counts[0]).enumerate() {
		playing_card_features(
			c,
			&mut out[off + i * CARD_F..off + (i + 1) * CARD_F],
			ox,
			PlayingZone::HandOrShop,
		);
	}
	off += MAX_HAND * CARD_F;

	counts[1] = g.areas.jokers.len().min(MAX_JOKERS);
	for (i, c) in g.areas.jokers.iter().take(counts[1]).enumerate() {
		let slice = &mut out[off + i * CARD_F..off + (i + 1) * CARD_F];
		non_playing_card_features(g, c, slice, ox);
		slice[20] = if ((joker_triggerable >> i) & 1) != 0 {
			1.0
		} else {
			0.0
		};
		slice[21] = if ((joker_filter_active >> i) & 1) != 0 {
			1.0
		} else {
			0.0
		};
	}
	off += MAX_JOKERS * CARD_F;

	counts[2] = g.areas.consumables.len().min(MAX_CONS);
	for (i, c) in g.areas.consumables.iter().take(counts[2]).enumerate() {
		non_playing_card_features(
			g,
			c,
			&mut out[off + i * CARD_F..off + (i + 1) * CARD_F],
			ox_open,
		);
	}
	off += MAX_CONS * CARD_F;

	counts[3] = if g.shop.open {
		g.areas.shop_jokers.len().min(MAX_SHOP)
	} else {
		0
	};
	for (i, c) in g.areas.shop_jokers.iter().take(counts[3]).enumerate() {
		let slice = &mut out[off + i * CARD_F..off + (i + 1) * CARD_F];
		match c {
			AnyCard::Playing(pc) => {
				playing_card_features(pc, slice, ox_open, PlayingZone::HandOrShop);
			}
			AnyCard::Card(cc) => non_playing_card_features(g, cc, slice, ox_open),
		}
	}
	off += MAX_SHOP * CARD_F;

	counts[4] = if g.shop.open {
		g.areas.shop_vouchers.len().min(MAX_VOUCH)
	} else {
		0
	};
	for (i, c) in g.areas.shop_vouchers.iter().take(counts[4]).enumerate() {
		non_playing_card_features(
			g,
			c,
			&mut out[off + i * CARD_F..off + (i + 1) * CARD_F],
			ox_open,
		);
	}
	off += MAX_VOUCH * CARD_F;

	counts[5] = if g.shop.open {
		g.areas.shop_boosters.len().min(MAX_BOOST)
	} else {
		0
	};
	for (i, c) in g.areas.shop_boosters.iter().take(counts[5]).enumerate() {
		non_playing_card_features(
			g,
			c,
			&mut out[off + i * CARD_F..off + (i + 1) * CARD_F],
			ox_open,
		);
	}
	off += MAX_BOOST * CARD_F;

	counts[6] = if g.pack.open.is_some() {
		g.areas.pack_cards.len().min(MAX_PACK)
	} else {
		0
	};
	for (i, c) in g.areas.pack_cards.iter().take(counts[6]).enumerate() {
		let slice = &mut out[off + i * CARD_F..off + (i + 1) * CARD_F];
		match c {
			AnyCard::Playing(pc) => playing_card_features(pc, slice, ox_open, PlayingZone::Pack),
			AnyCard::Card(cc) => non_playing_card_features(g, cc, slice, ox_open),
		}
	}
	off + MAX_PACK * CARD_F
}

/// Writes the deck rows, sorted by rank, suit and center so that they show
/// nothing of the draw order, and returns their number.
///
/// With face-down cards hidden, the rows are the cards the player has not
/// seen placed (the game's "remaining" deck view): the draw pile, the hand
/// cards that lie face down and the cards discarded face down. Cards that
/// sort alike are then ordered by the rest of their row, so that the rows do
/// not depend on which of those cards are where.
fn write_deck(g: &Game, ox: &ObsCtx, ox_open: &ObsCtx, out: &mut [f32]) -> usize {
	fn keyed(c: &PlayingCard) -> u32 {
		(u32::from(c.rank.id() + 1) << 24)
			| (u32::from(c.suit as u8 + 1) << 16)
			| u32::from(center_id(c.center()) + 1)
	}
	if !ox.hide {
		let mut cards: Vec<(u32, &PlayingCard)> =
			g.areas.deck.iter().map(|c| (keyed(c), c)).collect();
		cards.sort_by_key(|a| a.0);
		for (&(_, c), f) in cards.iter().zip(out.as_chunks_mut::<CARD_F>().0) {
			playing_card_features(c, f, ox_open, PlayingZone::Deck);
		}
		return cards.len().min(MAX_DECK);
	}
	// Precompute features once per unseen card so sort_by tie-breakers never re-encode rows.
	let mut cards: Vec<(u32, [f32; CARD_F])> = unseen_pool(&g.areas)
		.map(|c| {
			let mut f = [0.0; CARD_F];
			playing_card_features(c, &mut f, ox_open, PlayingZone::Deck);
			(keyed(c), f)
		})
		.collect();
	cards.sort_by(|a, b| {
		a.0.cmp(&b.0).then_with(|| {
			a.1.iter()
				.zip(&b.1)
				.map(|(x, y)| x.total_cmp(y))
				.find(|order| order.is_ne())
				.unwrap_or(Ordering::Equal)
		})
	});
	for ((_, row), f) in cards.iter().zip(out.as_chunks_mut::<CARD_F>().0) {
		f.copy_from_slice(row);
	}
	cards.len().min(MAX_DECK)
}

fn write_tail(g: &Game, counts: &mut [usize; 10], out: &mut [f32]) {
	let mut off = 0usize;
	let nt = g.tags.held.len().min(MAX_TAGS);
	counts[8] = nt;
	for (i, tg) in g.tags.held.iter().take(nt).enumerate() {
		out[off + i * TAG_F] = f32::from(tag_id(tg.kind) + 1);
		out[off + i * TAG_F + 1] = tg.orbital_hand.map_or(0.0, |h| f32::from(h as u8 + 1));
	}
	off += MAX_TAGS * TAG_F;

	counts[9] = g.areas.discard.len();
	for (i, &c) in counts.iter().enumerate() {
		out[off + i] = num::feat(num::float(c));
	}
	off += 10;

	out[off] = g
		.blind_select
		.skip_tags
		.small
		.map_or(0.0, |t| f32::from(tag_id(t) + 1));
	out[off + 1] = g
		.blind_select
		.skip_tags
		.big
		.map_or(0.0, |t| f32::from(tag_id(t) + 1));
	out[off + 2] = f32::from(blind_id(g.blind_select.boss) + 1);
	off += 3;

	off += N_JOKER_KEYS + HAND_TARGET_F + BOUNTY_F + TARGET_F;
	write_round_ctx(g, &mut out[off..off + ROUND_CTX_F]);
}

/// Writes the selection observation of `g` to the first [`SEL_F`] floats of
/// `out`.
pub(super) fn write_obs_selection(g: &Game, out: &mut [f32]) {
	out[..SEL_F].fill(0.0);
	out[7] = num::feat((g.blind.chips - g.round.chips).max(0.0));
}

/// Writes the hand context `core` of `g` to the first [`HS_CTX`] ints of
/// `out`.
pub(super) fn write_hand_ctx(g: &Game, core: &CoreCtx, out: &mut [i32]) {
	out[..HS_CTX].fill(0);
	if g.flow.state != State::SelectingHand || g.is_terminal() {
		return;
	}
	for (i, slot) in out.iter_mut().enumerate().take(core.nh) {
		let forced_bit = (core.forced >> i) & 1 != 0;
		let eligible = ((core.elig_mask >> i) & 1) != 0 || forced_bit;
		if !eligible {
			continue;
		}
		let rank = if core.rank[i] >= 0 {
			i32::from(core.rank[i]) + 2
		} else {
			0
		};
		let stone = i32::from(core.rank[i] < 0);
		let forced = i32::from(forced_bit);
		*slot = rank | (i32::from(core.suit[i]) << 4) | (stone << 8) | (forced << 9) | (1 << 10);
	}
	out[24] = num::id(core.nh);
	out[25] = i32::from(core.ff) | (i32::from(core.sc) << 1);
	out[28] = num::id(core.lo);
	out[29] = num::id(core.hi);
}
