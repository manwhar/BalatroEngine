//! Fast, zero-allocation Balatro combat play evaluator (`score_fast`).
//!
//! Computes accurate score estimates (`min` + `expected`), held-card economy,
//! scaling deltas, and glass risk in ~200–400 ns without cloning [`Game`]'s
//! `EventQueue` or RNG buffers. Used to rank all candidate plays and evaluate
//! CRN post-discard draws; exact scoring decisions for live PLAY commits are
//! verified by `Game::preview_play` across zero-peeking [`Scenarios`].

use std::array::from_fn;

use crate::card::{Kind, PlayingCard, SuitTest};
use crate::data::{Back, BlindKind, Edition, Enhancement, HandType, Joker, Rank, Rarity, Seal, Suit, Voucher};
use crate::game::{Game, HandLevels};
use crate::hand_eval::{self, EvalFlags, MAX_EVAL_CARDS, PokerHands};
use crate::num;
use crate::rng::lua_mod;
use crate::round::debuffs_play;

const MAX_JOKERS_INLINE: usize = 16;

/// Output of [`ScoreEnv::eval`].
#[derive(Clone, Copy, Debug, Default)]
pub struct FastEval {
	pub hand_type: Option<HandType>,
	pub expected_score: f64,
	pub min_score: f64,
	pub debuffed_hand: bool,
	pub held_value: f64,
	pub econ_delta: f64,
	/// End-of-round held dollars (e.g. Gold Cards) paid ONLY when the hand clears the blind.
	pub end_round_econ: f64,
	pub scale_delta: f64,
	pub glass_count: usize,
	pub resets_bus: bool,
	pub resets_obelisk: bool,
	pub blind_triggered: bool,
}

#[derive(Clone, Copy, Debug)]
struct ResolvedJoker {
	kind: Joker,
	edition: Option<Edition>,
	debuff: bool,
	rarity: Rarity,
	blueprinted: bool,
	chips: f64,
	mult: f64,
	x_mult: f64,
	caino_xmult: f64,
	stone_tally: f64,
	steel_tally: f64,
	driver_tally: f64,
	to_do: Option<HandType>,
	loyalty_ready: bool,
}

/// Precomputed round/joker/voucher snapshot used to evaluate hundreds of hands fast.
#[derive(Clone, Debug)]
pub struct ScoreEnv {
	pub plasma: bool,
	pub flint: bool,
	pub observatory: bool,
	pub has_hidden_joker: bool,
	pub has_splash: bool,
	pub has_baseball: bool,
	pub has_smeared: bool,
	pub has_pareidolia: bool,
	pub has_blueprint_or_brainstorm: bool,
	pub eval_flags: EvalFlags,
	pub hands: HandLevels,
	pub most_played_hand: HandType,
	pub blind_kind: Option<BlindKind>,
	pub blind_disabled: bool,
	pub blind_chips: f64,
	pub round_chips: f64,
	pub hands_left_now: f64,
	pub discards_left: f64,
	pub probabilities: f64,
	pub dollars: f64,
	pub tarot_usage: f64,
	pub deck_len: f64,
	pub missing_deck_cards: f64,
	pub joker_count: usize,
	pub cons_room: bool,
	pub observatory_planets: [u8; 12],
	pub idol_rank: Rank,
	pub idol_suit: Suit,
	pub ancient_suit: Suit,
	jokers: [Option<ResolvedJoker>; MAX_JOKERS_INLINE],
	n_jokers: usize,
	raw_joker_kinds: [Option<(Joker, Option<Edition>, bool, Rarity)>; MAX_JOKERS_INLINE],
	raw_ab_xmult: [f64; MAX_JOKERS_INLINE],
	raw_ab_mult: [f64; MAX_JOKERS_INLINE],
	raw_ab_chips: [f64; MAX_JOKERS_INLINE],
	raw_ab_caino: [f64; MAX_JOKERS_INLINE],
	raw_ab_stone: [f64; MAX_JOKERS_INLINE],
	raw_ab_steel: [f64; MAX_JOKERS_INLINE],
	raw_ab_driver: [f64; MAX_JOKERS_INLINE],
	raw_ab_todo: [Option<HandType>; MAX_JOKERS_INLINE],
}

impl ScoreEnv {
	/// Builds a [`ScoreEnv`] from `g`, respecting `hide_face_down` zero-peeking rules.
	#[must_use]
	pub fn from_game(g: &Game, hide_face_down: bool) -> ScoreEnv {
		let has_hidden_joker = hide_face_down && g.areas.jokers.iter().any(|j| j.core.face_down);
		let mut observatory_planets = [0u8; 12];
		for c in &g.areas.consumables {
			if let Kind::Planet(p) = c.kind {
				observatory_planets[p.hand() as usize] += 1;
			}
		}

		// Replicate derived joker tallies cleanly on visible cards when hidden isn't masking jokers.
		let mut steel_tally = 0.0f64;
		let mut stone_tally = 0.0f64;
		let mut driver_tally = 0.0f64;
		for c in g.areas.playing_cards() {
			if c.enhancement == Enhancement::Steel {
				steel_tally += 1.0;
			} else if c.enhancement == Enhancement::Stone {
				stone_tally += 1.0;
			}
			if c.enhancement != Enhancement::Base {
				driver_tally += 1.0;
			}
		}
		let sell_total = g.areas.joker_sell_total();
		let n_jk_total = num::float(g.areas.jokers.len());
		let stencils = num::float(
			g.areas
				.jokers
				.iter()
				.filter(|c| c.is_joker(Joker::Stencil))
				.count(),
		);
		let j_limit = g.areas.limits.jokers.limit;
		let skips = g.run.skips;

		let n_jokers = if has_hidden_joker {
			0
		} else {
			g.areas.jokers.len().min(MAX_JOKERS_INLINE)
		};

		let mut raw_kinds = [None; MAX_JOKERS_INLINE];
		let mut raw_xmults = [1.0f64; MAX_JOKERS_INLINE];
		let mut raw_add_mult = [0.0f64; MAX_JOKERS_INLINE];
		let mut raw_c = [0.0f64; MAX_JOKERS_INLINE];
		let mut raw_caino = [1.0f64; MAX_JOKERS_INLINE];
		let mut raw_stone = [0.0f64; MAX_JOKERS_INLINE];
		let mut raw_steel = [0.0f64; MAX_JOKERS_INLINE];
		let mut raw_driver = [0.0f64; MAX_JOKERS_INLINE];
		let mut raw_todo = [None; MAX_JOKERS_INLINE];
		let mut has_bp_bs = false;
		let mut has_baseball = false;

		for (i, jc) in g.areas.jokers.iter().take(n_jokers).enumerate() {
			let jk = jc.joker().expect("joker slot holds Joker");
			if matches!(jk, Joker::Blueprint | Joker::Brainstorm) {
				has_bp_bs = true;
			}
			if jk == Joker::Baseball && !jc.core.debuff {
				has_baseball = true;
			}
			raw_kinds[i] = Some((jk, jc.core.edition, jc.core.debuff, jk.rarity()));
			raw_c[i] = jc.ab.chips;
			raw_add_mult[i] = match jk {
				Joker::Swashbuckler => (sell_total - jc.core.sell_cost).max(0.0),
				_ => jc.ab.mult,
			};
			raw_xmults[i] = match jk {
				Joker::Throwback => 1.0 + skips * 0.25,
				Joker::Stencil => (j_limit - n_jk_total) + stencils,
				_ => jc.ab.x_mult,
			};
			raw_caino[i] = jc.ab.caino_xmult;
			raw_stone[i] = stone_tally;
			raw_steel[i] = steel_tally;
			raw_driver[i] = driver_tally;
			raw_todo[i] = jc.ab.to_do;
		}

		let mut env = ScoreEnv {
			plasma: g.setup.back == Back::Plasma,
			flint: g.blind.active(BlindKind::Flint),
			observatory: g.history.used_vouchers.contains(Voucher::Observatory),
			has_hidden_joker,
			has_splash: !has_hidden_joker && g.areas.has_joker(Joker::Splash),
			has_baseball,
			has_smeared: g.areas.smeared(),
			has_pareidolia: g.areas.pareidolia(),
			has_blueprint_or_brainstorm: has_bp_bs,
			eval_flags: g.areas.eval_flags(),
			hands: g.hands,
			most_played_hand: g.round.most_played_hand,
			blind_kind: (!g.blind.disabled).then_some(g.blind.kind).flatten(),
			blind_disabled: g.blind.disabled,
			blind_chips: g.blind.chips,
			round_chips: g.round.chips,
			hands_left_now: g.round.hands_left,
			discards_left: g.round.discards_left,
			probabilities: g.run.probabilities,
			dollars: g.run.dollars + g.run.dollar_buffer,
			tarot_usage: g.history.consumable_usage_tarot,
			deck_len: num::float(g.areas.deck.len()),
			missing_deck_cards: (g.run.starting_deck_size
				- num::float(g.areas.playing_card_count()))
			.max(0.0),
			joker_count: g.areas.jokers.len(),
			cons_room: g.areas.consumable_room_after_queued(),
			observatory_planets,
			idol_rank: g.round.idol_card.rank,
			idol_suit: g.round.idol_card.suit,
			ancient_suit: g.round.ancient_suit,
			jokers: [None; MAX_JOKERS_INLINE],
			n_jokers,
			raw_joker_kinds: raw_kinds,
			raw_ab_xmult: raw_xmults,
			raw_ab_mult: raw_add_mult,
			raw_ab_chips: raw_c,
			raw_ab_caino: raw_caino,
			raw_ab_stone: raw_stone,
			raw_ab_steel: raw_steel,
			raw_ab_driver: raw_driver,
			raw_ab_todo: raw_todo,
		};
		env.resolve_joker_copies(g);
		env
	}

	fn resolve_joker_copies(&mut self, g: &Game) {
		for i in 0..self.n_jokers {
			let Some((own_kind, own_ed, own_deb, own_rar)) = self.raw_joker_kinds[i] else {
				continue;
			};
			if own_deb {
				continue;
			}
			let mut cur = i;
			let mut seen = 0u32;
			let mut resolved = Some(i);
			let mut copied = false;
			while (seen & (1u32 << cur)) == 0 {
				seen |= 1u32 << cur;
				let Some((k, _, deb, _)) = self.raw_joker_kinds[cur] else {
					resolved = None;
					break;
				};
				if deb && cur != i {
					resolved = None;
					break;
				}
				match k {
					Joker::Blueprint => {
						copied = true;
						if cur + 1 < self.n_jokers {
							cur += 1;
						} else {
							resolved = None;
							break;
						}
					}
					Joker::Brainstorm => {
						copied = true;
						if self.n_jokers > 0 {
							cur = 0;
						} else {
							resolved = None;
							break;
						}
					}
					_ => {
						resolved = Some(cur);
						break;
					}
				}
			}
			if (seen & (1u32 << cur)) != 0 && copied && matches!(self.raw_joker_kinds[cur].map(|x| x.0), Some(Joker::Blueprint | Joker::Brainstorm)) {
				resolved = None;
			}
			if let Some(ti) = resolved {
				let (tk, _, t_deb, _) = self.raw_joker_kinds[ti].expect("valid target index");
				if t_deb {
					continue;
				}
				// Blueprint/Brainstorm do not copy passive/incompatible jokers' own non-trigger abilities,
				// but preserving own edition on copier always applies.
				let jc_orig = &g.areas.jokers[ti];
				let loyalty_ready = if tk == Joker::LoyaltyCard {
					let every = 5.0;
					let rem = lua_mod(
						every - 1.0 - (g.run.hands_played - jc_orig.core.hands_played_at_create),
						every + 1.0,
					);
					rem == every
				} else {
					false
				};
				self.jokers[i] = Some(ResolvedJoker {
					kind: tk,
					edition: own_ed,
					debuff: false,
					rarity: own_rar,
					blueprinted: copied,
					chips: self.raw_ab_chips[ti],
					mult: self.raw_ab_mult[ti],
					x_mult: self.raw_ab_xmult[ti],
					caino_xmult: self.raw_ab_caino[ti],
					stone_tally: self.raw_ab_stone[ti],
					steel_tally: self.raw_ab_steel[ti],
					driver_tally: self.raw_ab_driver[ti],
					to_do: self.raw_ab_todo[ti],
					loyalty_ready,
				});
			} else {
				// Debuffed-target or broken chain copier still gets its own edition.
				self.jokers[i] = Some(ResolvedJoker {
					kind: own_kind,
					edition: own_ed,
					debuff: false,
					rarity: own_rar,
					blueprinted: copied,
					chips: 0.0,
					mult: 0.0,
					x_mult: 1.0,
					caino_xmult: 1.0,
					stone_tally: 0.0,
					steel_tally: 0.0,
					driver_tally: 0.0,
					to_do: None,
					loyalty_ready: false,
				});
			}
		}
	}

	/// Full zero-allocation fast evaluation matching active blind constraints.
	#[must_use]
	pub fn eval_in_game(
		&self, g: &Game, played: &[&PlayingCard], held: &[&PlayingCard], hide_face_down: bool,
	) -> FastEval {
		let mut out = FastEval::default();
		if played.is_empty() || played.len() > MAX_EVAL_CARDS {
			return out;
		}
		let mut fallback_cards: [Option<PlayingCard>; MAX_EVAL_CARDS] = from_fn(|_| None);
		let mut fallback_refs = [played[0]; MAX_EVAL_CARDS];
		let needs_masking = hide_face_down && played.iter().any(|c| c.core.face_down);
		let use_played: &[&PlayingCard] = if needs_masking {
			for (i, &c) in played.iter().enumerate() {
				if c.core.face_down {
					let mut blank = PlayingCard::new(0, Suit::Spades, Rank::Two);
					blank.enhancement = Enhancement::Stone;
					blank.core.debuff = true;
					fallback_cards[i] = Some(blank);
				}
			}
			for i in 0..played.len() {
				fallback_refs[i] = fallback_cards[i].as_ref().unwrap_or(played[i]);
			}
			&fallback_refs[..played.len()]
		} else {
			played
		};

		let ph: PokerHands = hand_eval::evaluate(use_played, self.eval_flags);
		let Some(top) = ph.top else {
			return out;
		};
		let ht = top.hand;
		out.hand_type = Some(ht);

		let mut n_matadors = 0usize;
		for ji in 0..self.n_jokers {
			if let Some(rj) = self.jokers[ji]
				&& !rj.debuff
				&& rj.kind == Joker::Matador
			{
				n_matadors += 1;
			}
		}

		if debuffs_play(&g.blind, use_played.len(), ht) {
			if !self.blind_disabled {
				out.blind_triggered = true;
				if n_matadors > 0 {
					out.econ_delta += 8.0 * num::float(n_matadors);
				}
			}
			out.debuffed_hand = true;
			return out;
		}

		// Scoring card mask (Splash scores all, else PokerHand core + Stone cards).
		let mut score_mask: u8 = if self.has_splash {
			u8::try_from((1u16 << use_played.len()) - 1).unwrap_or(0x1f)
		} else {
			let mut m = top.mask;
			for (i, c) in use_played.iter().enumerate() {
				if c.is_stone() {
					m |= 1u8 << i;
				}
			}
			m
		};
		let _ = &mut score_mask;

		let lvl = self.hands[ht];
		let (mut mult, mut chips) = if self.flint {
			((lvl.mult * 0.5 + 0.5).floor().max(1.0), (lvl.chips * 0.5 + 0.5).floor().max(0.0))
		} else {
			(lvl.mult, lvl.chips)
		};

		let mut min_mult = mult;
		let mut min_chips = chips;
		let hands_left_after = (self.hands_left_now - 1.0).max(0.0);

		// Precompute first face index in scoring order for Photograph.
		let mut first_face_idx: Option<usize> = None;
		let mut first_scoring_idx: Option<usize> = None;
		for i in 0..use_played.len() {
			if ((score_mask >> i) & 1) != 0 {
				if first_scoring_idx.is_none() {
					first_scoring_idx = Some(i);
				}
				if !use_played[i].core.debuff && first_face_idx.is_none() && use_played[i].is_face(self.has_pareidolia) {
					first_face_idx = Some(i);
				}
			}
		}

		// Pre-scoring joker scalings (`before` pass) & scaling/reset bookkeeping.
		let mut extra_green = 0.0f64;
		let mut bus_reset = false;
		let mut bus_gain = 0.0f64;
		let mut extra_sq = 0.0f64;
		let mut extra_runner = 0.0f64;
		let mut extra_trousers = 0.0f64;
		let mut obelisk_reset = false;
		let mut extra_obelisk = 0.0f64;

		let is_most_played = {
			let my_p = self.hands[ht].played + 1.0;
			HandType::PAIRS_ORDER.into_iter().all(|h| {
				let hl = &self.hands[h];
				let p = hl.played + if h == ht { 1.0 } else { 0.0 };
				h == ht || p < my_p || !hl.visible
			})
		};

		for ji in 0..self.n_jokers {
			let Some(rj) = self.jokers[ji] else {
				continue;
			};
			if rj.debuff || rj.blueprinted {
				continue;
			}
			match rj.kind {
				Joker::Trousers if ph.has(HandType::TwoPair) || ph.has(HandType::FullHouse) => {
					extra_trousers += 2.0;
					out.scale_delta += 1.0;
				}
				Joker::Square if use_played.len() == 4 => {
					extra_sq += 4.0;
					out.scale_delta += 1.0;
				}
				Joker::Runner if ph.has(HandType::Straight) => {
					extra_runner += 15.0;
					out.scale_delta += 1.5;
				}
				Joker::RideTheBus => {
					let any_face = (0..use_played.len()).any(|i| {
						((score_mask >> i) & 1) != 0 && use_played[i].is_face(self.has_pareidolia)
					});
					if any_face {
						if rj.mult > 0.0 {
							bus_reset = true;
							out.resets_bus = true;
						}
					} else {
						bus_gain += 1.0;
						out.scale_delta += 1.0;
					}
				}
				Joker::GreenJoker => {
					extra_green += 1.0;
					out.scale_delta += 1.0;
				}
				Joker::Obelisk => {
					if is_most_played {
						if rj.x_mult > 1.0 {
							obelisk_reset = true;
							out.resets_obelisk = true;
						}
					} else {
						extra_obelisk += 0.2;
						out.scale_delta += 1.5;
					}
				}
				_ => {}
			}
		}

		// Played cards pass (with retriggers).
		let mut any_scoring_debuff = false;
		for i in 0..use_played.len() {
			if ((score_mask >> i) & 1) == 0 {
				continue;
			}
			let c = use_played[i];
			let cb = c.chip_bonus();
			if c.core.debuff {
				any_scoring_debuff = true;
				chips += cb;
				min_chips += cb;
				continue;
			}
			if c.enhancement == Enhancement::Glass {
				out.glass_count += 1;
			}
			let mut reps = 1u32 + u32::from(c.seal == Some(Seal::Red));
			for ji in 0..self.n_jokers {
				let Some(rj) = self.jokers[ji] else {
					continue;
				};
				if rj.debuff {
					continue;
				}
				match rj.kind {
					Joker::SockAndBuskin if c.is_face(self.has_pareidolia) => reps += 1,
					Joker::HangingChad if first_scoring_idx == Some(i) => reps += 2,
					Joker::Dusk if hands_left_after == 0.0 => reps += 1,
					Joker::Selzer => reps += 1,
					Joker::Hack if c.effective_rank().is_some_and(|r| r <= Rank::Five) => {
						reps += 1;
					}
					_ => {}
				}
			}
			let rep_f = f64::from(reps);
			if c.seal == Some(Seal::Gold) {
				out.econ_delta += 3.0 * rep_f;
			}
			for _ in 0..reps {
				chips += cb;
				min_chips += cb;
				match c.enhancement {
					Enhancement::Mult => {
						mult += 4.0;
						min_mult += 4.0;
					}
					Enhancement::Lucky => {
						let pm = (self.probabilities / 5.0).clamp(0.0, 1.0);
						mult += 20.0 * pm;
						let pd = (self.probabilities / 15.0).clamp(0.0, 1.0);
						out.econ_delta += 20.0 * pd;
					}
					Enhancement::Glass => {
						mult *= 2.0;
						min_mult *= 2.0;
					}
					_ => {}
				}
				if let Some(ed) = c.core.edition {
					if let Some(ec) = ed.chips() {
						chips += ec;
						min_chips += ec;
					}
					if let Some(em) = ed.mult() {
						mult += em;
						min_mult += em;
					}
					if let Some(ex) = ed.x_mult() {
						mult *= ex;
						min_mult *= ex;
					}
				}
				for ji in 0..self.n_jokers {
					let Some(rj) = self.jokers[ji] else {
						continue;
					};
					if rj.debuff {
						continue;
					}
					match rj.kind {
						Joker::Hiker => out.scale_delta += 0.3,
						Joker::Wee if c.has_rank(Rank::Two) => out.scale_delta += 0.8,
						Joker::Photograph if first_face_idx == Some(i) => {
							mult *= 2.0;
							min_mult *= 2.0;
						}
						Joker::J8Ball if self.cons_room && c.has_rank(Rank::Eight) => {
							out.econ_delta += 0.8 * (self.probabilities / 4.0).clamp(0.0, 1.0);
						}
						Joker::Idol
							if c.effective_rank() == Some(self.idol_rank)
								&& c.is_suit(self.idol_suit, SuitTest::Scoring, self.has_smeared) =>
						{
							mult *= 2.0;
							min_mult *= 2.0;
						}
						Joker::ScaryFace if c.is_face(self.has_pareidolia) => {
							chips += 30.0;
							min_chips += 30.0;
						}
						Joker::Smiley if c.is_face(self.has_pareidolia) => {
							mult += 5.0;
							min_mult += 5.0;
						}
						Joker::Ticket if c.enhancement == Enhancement::Gold => out.econ_delta += 4.0,
						Joker::Business if c.is_face(self.has_pareidolia) => {
							out.econ_delta += 2.0 * (self.probabilities / 2.0).clamp(0.0, 1.0);
						}
						Joker::Scholar if c.has_rank(Rank::Ace) => {
							chips += 20.0;
							min_chips += 20.0;
							mult += 4.0;
							min_mult += 4.0;
						}
						Joker::WalkieTalkie if c.has_rank(Rank::Ten) || c.has_rank(Rank::Four) => {
							chips += 10.0;
							min_chips += 10.0;
							mult += 4.0;
							min_mult += 4.0;
						}
						Joker::Fibonacci
							if matches!(
								c.effective_rank(),
								Some(Rank::Two | Rank::Three | Rank::Five | Rank::Eight | Rank::Ace)
							) =>
						{
							mult += 8.0;
							min_mult += 8.0;
						}
						Joker::EvenSteven
							if c.effective_rank()
								.is_some_and(|r| r <= Rank::Ten && r.id() % 2 == 0) =>
						{
							mult += 4.0;
							min_mult += 4.0;
						}
						Joker::OddTodd
							if c.effective_rank()
								.is_some_and(|r| (r <= Rank::Ten && r.id() % 2 == 1) || r == Rank::Ace) =>
						{
							chips += 31.0;
							min_chips += 31.0;
						}
						Joker::Triboulet if c.has_rank(Rank::Queen) || c.has_rank(Rank::King) => {
							mult *= 2.0;
							min_mult *= 2.0;
						}
						Joker::GreedyJoker
							if c.is_suit(Suit::Diamonds, SuitTest::Scoring, self.has_smeared) =>
						{
							mult += 3.0;
							min_mult += 3.0;
						}
						Joker::LustyJoker
							if c.is_suit(Suit::Hearts, SuitTest::Scoring, self.has_smeared) =>
						{
							mult += 3.0;
							min_mult += 3.0;
						}
						Joker::WrathfulJoker
							if c.is_suit(Suit::Spades, SuitTest::Scoring, self.has_smeared) =>
						{
							mult += 3.0;
							min_mult += 3.0;
						}
						Joker::GluttenousJoker
							if c.is_suit(Suit::Clubs, SuitTest::Scoring, self.has_smeared) =>
						{
							mult += 3.0;
							min_mult += 3.0;
						}
						Joker::RoughGem
							if c.is_suit(Suit::Diamonds, SuitTest::Scoring, self.has_smeared) =>
						{
							out.econ_delta += 1.0;
						}
						Joker::OnyxAgate
							if c.is_suit(Suit::Clubs, SuitTest::Scoring, self.has_smeared) =>
						{
							mult += 7.0;
							min_mult += 7.0;
						}
						Joker::Arrowhead
							if c.is_suit(Suit::Spades, SuitTest::Scoring, self.has_smeared) =>
						{
							chips += 50.0;
							min_chips += 50.0;
						}
						Joker::Bloodstone
							if c.is_suit(Suit::Hearts, SuitTest::Scoring, self.has_smeared) =>
						{
							let pb = (self.probabilities / 2.0).clamp(0.0, 1.0);
							mult *= 1.0 + 0.5 * pb;
							if pb >= 1.0 {
								min_mult *= 1.5;
							}
						}
						Joker::Ancient
							if c.is_suit(self.ancient_suit, SuitTest::Scoring, self.has_smeared) =>
						{
							mult *= 1.5;
							min_mult *= 1.5;
						}
						_ => {}
					}
				}
			}
		}

		// Held cards pass (Steel, Baron, Shoot the Moon, Raised Fist, Mime + Red Seal + Gold/Blue Seals).
		let mime_reps: u32 = (0..self.n_jokers)
			.filter(|&ji| {
				self.jokers[ji].is_some_and(|r| !r.debuff && r.kind == Joker::Mime)
			})
			.count()
			.try_into()
			.unwrap_or(0);
		let mut lowest_rf: Option<(usize, Rank)> = None;
		for (hi, c) in held.iter().enumerate() {
			if hide_face_down && c.core.face_down {
				continue;
			}
			if !c.is_stone() && lowest_rf.is_none_or(|(_, r)| r >= c.rank) {
				lowest_rf = Some((hi, c.rank));
			}
		}

		let mut blue_room_used = 0usize;
		let all_held_black = held.iter().all(|c| {
			!(hide_face_down && c.core.face_down) && c.is_black(self.has_smeared)
		});

		for (hi, c) in held.iter().enumerate() {
			if hide_face_down && c.core.face_down {
				continue;
			}
			let trig = 1u32 + u32::from(!c.core.debuff && c.seal == Some(Seal::Red)) + mime_reps;
			let tf = f64::from(trig);
			if !c.core.debuff {
				if c.enhancement == Enhancement::Gold {
					out.held_value += 0.6 * tf;
					out.end_round_econ += 3.0 * tf;
				}
				if c.seal == Some(Seal::Blue) {
					if self.cons_room && blue_room_used == 0 {
						out.held_value += 1.0;
						blue_room_used += 1;
					} else if self.cons_room {
						out.held_value += 0.25;
					} else if blue_room_used == 0 {
						// Preserve first Blue Seal even if consumable slots are temporarily full.
						out.held_value += 0.35;
						blue_room_used += 1;
					} else {
						out.held_value += 0.15;
					}
				}
				if c.seal == Some(Seal::Purple) && self.cons_room && self.discards_left >= 1.0 {
					// Keep Purple Seals in hand during Play so discards can trigger them.
					out.held_value += 0.45;
				}
				if c.enhancement == Enhancement::Steel {
					out.held_value += 0.5 * tf;
					for _ in 0..trig {
						mult *= 1.5;
						min_mult *= 1.5;
					}
				}
			}
			for ji in 0..self.n_jokers {
				let Some(rj) = self.jokers[ji] else {
					continue;
				};
				if rj.debuff || c.core.debuff {
					continue;
				}
				match rj.kind {
					Joker::Baron if c.has_rank(Rank::King) => {
						out.held_value += 0.75 * tf;
						for _ in 0..trig {
							mult *= 1.5;
							min_mult *= 1.5;
						}
					}
					Joker::ShootTheMoon if c.has_rank(Rank::Queen) => {
						out.held_value += 0.35 * tf;
						mult += 13.0 * tf;
						min_mult += 13.0 * tf;
					}
					Joker::ReservedParking if c.is_face(self.has_pareidolia) => {
						let p_park = (self.probabilities / 2.0).clamp(0.0, 1.0);
						out.econ_delta += p_park * tf;
						out.held_value += 0.25 * p_park * tf;
					}
					Joker::RaisedFist if lowest_rf.is_some_and(|(li, _)| li == hi) => {
						mult += 2.0 * c.rank.nominal() * tf;
						min_mult += 2.0 * c.rank.nominal() * tf;
					}
					_ => {}
				}
			}
		}

		let blind_triggered = any_scoring_debuff
			|| (!self.blind_disabled
				&& (matches!(
					self.blind_kind,
					Some(BlindKind::Hook | BlindKind::Tooth | BlindKind::Flint)
				) || (self.blind_kind == Some(BlindKind::FinalHeart) && self.joker_count > 0)
					|| (self.blind_kind == Some(BlindKind::Arm) && self.hands[ht].level > 1.0)
					|| (self.blind_kind == Some(BlindKind::Ox) && ht == self.most_played_hand)));
		out.blind_triggered = blind_triggered;

		// Main joker pass (in exact left-to-right joker order, including editions & Baseball Card).
		for ji in 0..self.n_jokers {
			let Some(rj) = self.jokers[ji] else {
				continue;
			};
			if !rj.debuff
				&& let Some(ed) = rj.edition
			{
				if let Some(ec) = ed.chips() {
					chips += ec;
					min_chips += ec;
				}
				if let Some(em) = ed.mult() {
					mult += em;
					min_mult += em;
				}
			}
			if !rj.debuff {
				if rj.kind == Joker::TodoList && rj.to_do == Some(ht) {
					out.econ_delta += 4.0;
				}
				if rj.kind == Joker::Matador && blind_triggered {
					out.econ_delta += 8.0;
				}
				let (dc, dm, xm_opt, exp_m, min_m_delta) =
					self.joker_main_contribution(&rj, ht, &ph, use_played, all_held_black, extra_green, bus_reset, bus_gain, extra_sq, extra_runner, extra_trousers, obelisk_reset, extra_obelisk);
				chips += dc;
				min_chips += dc;
				mult += dm + exp_m;
				min_mult += dm + min_m_delta;
				if let Some(x) = xm_opt {
					mult *= x;
					min_mult *= x;
				}
				if self.has_baseball && rj.rarity == Rarity::Uncommon {
					mult *= 1.5;
					min_mult *= 1.5;
				}
				if let Some(ed) = rj.edition
					&& let Some(ex) = ed.x_mult()
				{
					mult *= ex;
					min_mult *= ex;
				}
			}
		}

		// Observatory held Planet 1.5x multipliers.
		if self.observatory {
			let cnt = self.observatory_planets[ht as usize];
			for _ in 0..cnt {
				mult *= 1.5;
				min_mult *= 1.5;
			}
		}

		if self.blind_kind == Some(BlindKind::Tooth) && !self.blind_disabled {
			out.econ_delta -= num::float(use_played.len());
		}

		let final_score = if self.plasma {
			let hc = ((chips + mult) / 2.0).floor();
			hc * hc
		} else {
			(chips * mult).floor()
		};
		let final_min = if self.plasma {
			let hc = ((min_chips + min_mult) / 2.0).floor();
			hc * hc
		} else {
			(min_chips * min_mult).floor()
		};
		out.expected_score = final_score.max(0.0);
		out.min_score = final_min.max(0.0);
		out
	}

	#[expect(clippy::too_many_arguments, reason = "pure read-only joker scoring dispatch")]
	fn joker_main_contribution(
		&self, rj: &ResolvedJoker, ht: HandType, ph: &PokerHands, played: &[&PlayingCard],
		all_held_black: bool, extra_green: f64, bus_reset: bool, bus_gain: f64, extra_sq: f64,
		extra_runner: f64, extra_trousers: f64, obelisk_reset: bool, extra_obelisk: f64,
	) -> (f64, f64, Option<f64>, f64, f64) {
		use Joker as J;
		let (mut dc, mut dm, mut xm, mut exp_m, mut min_m) = (0.0f64, 0.0f64, None, 0.0f64, 0.0f64);
		match rj.kind {
			J::LoyaltyCard if rj.loyalty_ready => xm = Some(4.0),
			J::Jolly if ph.has(HandType::Pair) => dm = 8.0,
			J::Sly if ph.has(HandType::Pair) => dc = 50.0,
			J::Duo if ph.has(HandType::Pair) && rj.x_mult > 1.0 => xm = Some(rj.x_mult),
			J::Zany if ph.has(HandType::ThreeOfAKind) => dm = 12.0,
			J::Wily if ph.has(HandType::ThreeOfAKind) => dc = 100.0,
			J::Trio if ph.has(HandType::ThreeOfAKind) && rj.x_mult > 1.0 => xm = Some(rj.x_mult),
			J::Mad if ph.has(HandType::TwoPair) => dm = 10.0,
			J::Clever if ph.has(HandType::TwoPair) => dc = 80.0,
			J::Crazy if ph.has(HandType::Straight) => dm = 12.0,
			J::Devious if ph.has(HandType::Straight) => dc = 100.0,
			J::Order if ph.has(HandType::Straight) && rj.x_mult > 1.0 => xm = Some(rj.x_mult),
			J::Droll if ph.has(HandType::Flush) => dm = 10.0,
			J::Crafty if ph.has(HandType::Flush) => dc = 80.0,
			J::Tribe if ph.has(HandType::Flush) && rj.x_mult > 1.0 => xm = Some(rj.x_mult),
			J::Family if ph.has(HandType::FourOfAKind) && rj.x_mult > 1.0 => xm = Some(rj.x_mult),
			J::Half if played.len() <= 3 => dm = 20.0,
			J::Abstract => dm = 3.0 * num::float(self.joker_count),
			J::Acrobat if (self.hands_left_now - 1.0).max(0.0) == 0.0 => xm = Some(3.0),
			J::MysticSummit if self.discards_left == 0.0 => dm = 15.0,
			J::Misprint => exp_m = 11.5,
			J::Banner if self.discards_left > 0.0 => dc = self.discards_left * 30.0,
			J::Stuntman => dc = 250.0,
			J::Supernova => dm = self.hands[ht].played + 1.0,
			J::FlowerPot if flower_pot_match(played, self.has_smeared) => xm = Some(3.0),
			J::SeeingDouble if seeing_double_match(played, self.has_smeared) => xm = Some(2.0),
			J::BlueJoker if self.deck_len > 0.0 => dc = 2.0 * self.deck_len,
			J::Erosion if self.missing_deck_cards > 0.0 => dm = 4.0 * self.missing_deck_cards,
			J::Bull if self.dollars > 0.0 => dc = 2.0 * self.dollars.max(0.0),
			J::Blackboard if all_held_black => xm = Some(3.0),
			J::Stencil if rj.x_mult > 1.0 => xm = Some(rj.x_mult),
			J::FortuneTeller if self.tarot_usage > 0.0 => dm = self.tarot_usage,
			J::GrosMichel => dm = 15.0,
			J::Cavendish => xm = Some(3.0),
			J::CardSharp if self.hands[ht].played_this_round >= 1.0 => xm = Some(3.0),
			J::Bootstraps if self.dollars >= 5.0 => dm = 2.0 * (self.dollars / 5.0).floor(),
			J::Wee | J::IceCream | J::Castle => dc = rj.chips.max(0.0),
			J::Square => dc = (rj.chips + extra_sq).max(0.0),
			J::Runner => dc = (rj.chips + extra_runner).max(0.0),
			J::Stone if rj.stone_tally > 0.0 => dc = 25.0 * rj.stone_tally,
			J::SteelJoker if rj.steel_tally > 0.0 => xm = Some(1.0 + 0.2 * rj.steel_tally),
			J::DriversLicense if rj.driver_tally >= 16.0 => xm = Some(3.0),
			J::Joker | J::Ceremonial | J::Swashbuckler | J::Flash | J::Popcorn | J::RedCard => {
				dm = rj.mult.max(0.0);
			}
			J::Trousers => dm = (rj.mult + extra_trousers).max(0.0),
			J::GreenJoker => dm = (rj.mult + extra_green).max(0.0),
			J::RideTheBus => {
				dm = if bus_reset {
					0.0
				} else {
					(rj.mult + bus_gain).max(0.0)
				};
			}
			J::Caino if rj.caino_xmult > 1.0 => xm = Some(rj.caino_xmult),
			J::Obelisk => {
				let v = if obelisk_reset {
					1.0
				} else {
					rj.x_mult + extra_obelisk
				};
				if v > 1.0 {
					xm = Some(v);
				}
			}
			_ => {
				if rj.x_mult > 1.0 {
					xm = Some(rj.x_mult);
				}
			}
		}
		if rj.kind == Joker::Misprint {
			min_m = 0.0;
		}
		(dc, dm, xm, exp_m, min_m)
	}
}

fn flower_pot_match(played: &[&PlayingCard], smeared: bool) -> bool {
	let mut seen = 0u8;
	for &wild in &[false, true] {
		let test = if wild {
			SuitTest::Scoring
		} else {
			SuitTest::IgnoreDebuff
		};
		for &c in played {
			if (c.enhancement == Enhancement::Wild) != wild {
				continue;
			}
			for (si, s) in [Suit::Hearts, Suit::Diamonds, Suit::Spades, Suit::Clubs]
				.into_iter()
				.enumerate()
			{
				if ((seen >> si) & 1) == 0 && c.is_suit(s, test, smeared) {
					seen |= 1u8 << si;
					break;
				}
			}
		}
	}
	seen == 0x0f
}

fn seeing_double_match(played: &[&PlayingCard], smeared: bool) -> bool {
	let mut seen = 0u8;
	for &c in played {
		if c.enhancement != Enhancement::Wild {
			for (si, s) in Suit::ALL.into_iter().enumerate() {
				if c.is_suit(s, SuitTest::Scoring, smeared) {
					seen |= 1u8 << si;
				}
			}
		}
	}
	for &c in played {
		if c.enhancement == Enhancement::Wild {
			for (si, s) in [Suit::Clubs, Suit::Diamonds, Suit::Spades, Suit::Hearts]
				.into_iter()
				.enumerate()
			{
				let bit_i = match s {
					Suit::Spades => 0,
					Suit::Hearts => 1,
					Suit::Clubs => 2,
					Suit::Diamonds => 3,
				};
				let _ = si;
				if ((seen >> bit_i) & 1) == 0 && c.is_suit(s, SuitTest::Scoring, smeared) {
					seen |= 1u8 << bit_i;
					break;
				}
			}
		}
	}
	let clubs_bit = Suit::Clubs as usize;
	((seen >> clubs_bit) & 1) != 0 && (seen & !(1u8 << clubs_bit)) != 0
}
