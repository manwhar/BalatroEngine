//! A native implementation of `RLBalatro`'s lean-actions environment: 152
//! discrete actions, 32 of them selection verbs that take cards, plays that
//! declare their poker hand, steps without a decision taken by the
//! environment itself, episodes that start from recorded games, and its
//! observation of 8282 floats.

mod combat_arms;
mod deckfix;
mod discard_preview;
mod hand_eval;
mod ids;
mod joker_filters;
mod macro_ctx;
mod obs;
mod order_mask;
mod script;
mod shop_preview;
mod tactical_preview;

use std::fmt::Write as _;
use std::sync::Arc;

pub use self::combat_arms::{COMBAT_ARM_F, MAX_COMBAT_ARMS};
pub use self::deckfix::{DeckMetrics, deck_metrics};
pub(crate) use self::hand_eval::{CoreCtx, HS_ANY, MAX_HAND, N_HANDS, core_ctx, core_ctx_filtered, core_rule};
use self::joker_filters::{FilterMode, combined_active_filter, triggerable_mask};
use self::hand_eval::{sel_ctx, sel_eval};
pub use self::hand_eval::{HS_CTX, straight_lut};
pub use self::ids::{jokers_by_key, vouchers_by_key};
#[cfg(test)]
use self::obs::write_obs;
use self::obs::{
	MAX_BOOST, MAX_CONS, MAX_JOKERS, MAX_PACK, MAX_SHOP, MAX_VOUCH, write_hand_ctx,
	write_obs_selection, write_obs_with_cache,
};
pub use self::obs::{OBS_GROUPS, OBS_SIZE, SEL_F};
pub(crate) use self::order_mask::order_may_matter;
use self::script::{Header, Step, skip_refused};
pub use self::script::{ScriptError, StartPoint, load_starts};
use crate::actions::Action;
use crate::card::{AnyCard, Card, CardLike, CardMask, Kind, PlayingCard};
use crate::data::{Back, Edition, Enhancement, Joker, Rank, Seal, Spectral, Tarot};
use crate::game::{Area, BlindSlot, Game, Phase, State};
use crate::obs::BuildPreview;
use crate::solver::{
	CombatDecision, CombatEconWeights, solve_combat_step,
};
use crate::{SEED_CHARS, Stake, consumables, num};

/// The number of actions: the length of the mask that
/// [`BalEnv::write_all_obs`] writes.
pub const N_ACTIONS: usize = 152;
/// The number of selection verbs, the actions that take cards (see
/// [`sel_verb_index`]).
pub const N_SEL_VERBS: usize = 32;
/// The most cards an action takes.
pub const MAX_PICKS: usize = 5;

/// Play the picked hand cards, whatever hand they make.
pub const ACT_PLAY: usize = 0;
/// Discard the picked hand cards.
pub const ACT_DISCARD: usize = 1;
/// Play the blind on offer.
pub const ACT_SELECT_BLIND: usize = 2;
/// Skip the blind on offer for its tag.
pub const ACT_SKIP_BLIND: usize = 3;
/// Reroll the boss blind.
pub const ACT_REROLL_BOSS: usize = 4;
/// Leave the round evaluation with its payout. The environment takes this
/// action itself, so it is never left to the caller.
pub const ACT_CASH_OUT: usize = 5;
/// Leave the shop.
pub const ACT_END_SHOP: usize = 6;
/// Reroll the shop.
pub const ACT_REROLL: usize = 7;
/// `ACT_BUY + i` buys shop card `i`.
pub const ACT_BUY: usize = 8;
/// `ACT_BUY_USE + i` buys shop card `i`, a consumable, and uses it at once.
pub const ACT_BUY_USE: usize = ACT_BUY + MAX_SHOP;
/// `ACT_REDEEM + i` redeems shop voucher `i`.
pub const ACT_REDEEM: usize = ACT_BUY_USE + MAX_SHOP;
/// `ACT_OPEN + i` opens shop booster pack `i`.
pub const ACT_OPEN: usize = ACT_REDEEM + MAX_VOUCH;
/// `ACT_PICK + i` takes card `i` of the open pack; a card that acts on hand
/// cards takes the picked ones.
pub const ACT_PICK: usize = ACT_OPEN + MAX_BOOST;
/// Skip the rest of the open pack.
pub const ACT_SKIP_PACK: usize = ACT_PICK + MAX_PACK;
/// `ACT_SELL_JOKER + i` sells joker `i`.
pub const ACT_SELL_JOKER: usize = ACT_SKIP_PACK + 1;
/// `ACT_SELL_CONS + i` sells consumable `i`.
pub const ACT_SELL_CONS: usize = ACT_SELL_JOKER + MAX_JOKERS;
/// `ACT_USE_CONS + i` uses consumable `i`; one that acts on hand cards takes
/// the picked ones.
pub const ACT_USE_CONS: usize = ACT_SELL_CONS + MAX_CONS;
/// 19 ids that are never legal. In `RLBalatro` they swap joker `i` with its
/// right neighbour, but only in its mode with one action per card toggle;
/// its lean-actions mode, the one implemented here, orders jokers with
/// [`ACT_REORDER_JOKERS`]. The ids stay so that the later ones keep their
/// numbers, which trained checkpoints depend on.
pub const ACT_JOKER_RIGHT: usize = ACT_USE_CONS + MAX_CONS;
/// 20 ids that are never legal, here as in `RLBalatro`, which names them for
/// moving joker `i` to the front. Kept like [`ACT_JOKER_RIGHT`].
pub const ACT_JOKER_FRONT: usize = ACT_JOKER_RIGHT + MAX_JOKERS - 1;
/// 20 ids that are never legal, here as in `RLBalatro`, which names them for
/// moving joker `i` to the back. Kept like [`ACT_JOKER_RIGHT`].
pub const ACT_JOKER_BACK: usize = ACT_JOKER_FRONT + MAX_JOKERS;
/// Move the picked jokers to the front, in pick order. Legal with two jokers
/// or more, once until another action changes the game.
pub const ACT_REORDER_JOKERS: usize = ACT_JOKER_BACK + MAX_JOKERS;
/// `ACT_PLAY_HAND + h` plays the picked hand cards as poker hand `h`, counted
/// in `HandType::ALL` order from Flush Five to Pair (High Card has no id:
/// [`ACT_PLAY`] plays any cards). A card can be picked only while the picks
/// can still be completed to that hand, and the picks can stop once they
/// hold it; cards picked after that are free.
pub const ACT_PLAY_HAND: usize = ACT_REORDER_JOKERS + 1;
const _: () = assert!(ACT_PLAY_HAND + (N_HANDS - 1) == N_ACTIONS);

const SEL_VERB_PLAY: usize = 0;
const SEL_VERB_DISCARD: usize = 1;
const SEL_VERB_USE_CONS: usize = 2;
const SEL_VERB_PICK: usize = SEL_VERB_USE_CONS + MAX_CONS;
const SEL_VERB_REORDER_JOKERS: usize = SEL_VERB_PICK + MAX_PACK;
const SEL_VERB_PLAY_HAND: usize = SEL_VERB_REORDER_JOKERS + 1;
const _: () = assert!(SEL_VERB_PLAY_HAND + (N_HANDS - 1) == N_SEL_VERBS);

fn seed_from_index(i: u64) -> String {
	let mut x = i
		.wrapping_mul(0x9e37_79b9_7f4a_7c15)
		.wrapping_add(0x632b_e59b_d9b4_e019);
	let mut s = String::with_capacity(8);
	for _ in 0..8 {
		x ^= x >> 29;
		x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
		s.push(char::from(SEED_CHARS[num::pick(x >> 32, SEED_CHARS.len())]));
	}
	s
}

/// The number of action `a` among the selection verbs, the actions that take
/// cards: [`ACT_PLAY`], [`ACT_DISCARD`], the ten [`ACT_USE_CONS`] and the
/// eight [`ACT_PICK`] actions, [`ACT_REORDER_JOKERS`] and the eleven
/// [`ACT_PLAY_HAND`] actions, in this order. `None` for any other action.
#[inline]
#[must_use]
pub fn sel_verb_index(a: usize) -> Option<usize> {
	if a == ACT_PLAY {
		Some(SEL_VERB_PLAY)
	} else if a == ACT_DISCARD {
		Some(SEL_VERB_DISCARD)
	} else if (ACT_USE_CONS..ACT_USE_CONS + MAX_CONS).contains(&a) {
		Some(SEL_VERB_USE_CONS + (a - ACT_USE_CONS))
	} else if (ACT_PICK..ACT_PICK + MAX_PACK).contains(&a) {
		Some(SEL_VERB_PICK + (a - ACT_PICK))
	} else if a == ACT_REORDER_JOKERS {
		Some(SEL_VERB_REORDER_JOKERS)
	} else if (ACT_PLAY_HAND..ACT_PLAY_HAND + N_HANDS - 1).contains(&a) {
		Some(SEL_VERB_PLAY_HAND + (a - ACT_PLAY_HAND))
	} else {
		None
	}
}

#[inline]
fn sel_verb_action(v: usize) -> usize {
	if v == SEL_VERB_PLAY {
		ACT_PLAY
	} else if v == SEL_VERB_DISCARD {
		ACT_DISCARD
	} else if (SEL_VERB_USE_CONS..SEL_VERB_USE_CONS + MAX_CONS).contains(&v) {
		ACT_USE_CONS + (v - SEL_VERB_USE_CONS)
	} else if (SEL_VERB_PICK..SEL_VERB_PICK + MAX_PACK).contains(&v) {
		ACT_PICK + (v - SEL_VERB_PICK)
	} else if v == SEL_VERB_REORDER_JOKERS {
		ACT_REORDER_JOKERS
	} else {
		ACT_PLAY_HAND + (v - SEL_VERB_PLAY_HAND)
	}
}

/// The hand that selection verb `v` declares, if it is a play.
#[inline]
fn hand_verb_target(v: usize) -> Option<usize> {
	if v == SEL_VERB_PLAY {
		Some(HS_ANY)
	} else if (SEL_VERB_PLAY_HAND..SEL_VERB_PLAY_HAND + N_HANDS - 1).contains(&v) {
		Some(v - SEL_VERB_PLAY_HAND)
	} else {
		None
	}
}

/// The options of a [`BalEnv`].
#[derive(Clone, Debug)]
pub struct BalConfig {
	/// The deck of a new run.
	pub back: Back,
	/// The stake of a new run.
	pub stake: Stake,
	/// The number of steps after which an episode is truncated.
	pub max_steps: i32,
	/// The reward for a blind beaten. Not paid with `reward_money`.
	pub reward_blind: f32,
	/// The reward for winning the run.
	pub reward_win: f32,
	/// Pay `log10` of the chips scored in the winning round in place of
	/// `reward_win`.
	pub reward_win_log: bool,
	/// Above 8, a won run goes on in Endless Mode and the episode ends when
	/// the boss of this ante is beaten, which pays the win reward again.
	/// Otherwise the episode ends with the win.
	pub endless_ante: i32,
	/// Added to the reward of a lost run.
	pub reward_lose: f32,
	/// On a loss, also pay the share of the failed blind's chips that was
	/// scored.
	pub reward_lose_partial: bool,
	/// Pay the dollars a step earns, divided by `money_per_reward`, in place
	/// of `reward_blind`. The partial credit of a loss is then multiplied by
	/// the failed blind's payout over `money_per_reward`.
	pub reward_money: bool,
	/// The dollars that pay a reward of 1 with `reward_money`. The rewards
	/// are only finite if it is positive and finite.
	pub money_per_reward: f32,
	/// Pay the episode's return as `log10` of its best hand score
	/// (`floor(chips x mult)`), as it improves: each hand that beats the best
	/// so far pays `log10(new best) - log10(old best)`, counting from the
	/// episode's own start. Replaces the blind, win, loss partial credit and
	/// money rewards. Exclusive with `reward_money`.
	pub reward_best_score: bool,
	/// The deck-fixing reward per bit, on top of the other rewards: at each
	/// round start (the first hand drawn), the fall of the deck's card
	/// entropy ([`DeckMetrics::idol_entropy`]) below its lowest this episode
	/// is paid times this, and the lowest moves down. The lowest starts at
	/// the deck the episode began with, a start point's included, so adding
	/// cards back costs nothing but pays nothing again until the deck is
	/// fixed further than before. 0 turns it off.
	pub reward_deckfix: f32,
	/// Pay this times the share of the blind's chips that a played hand
	/// scores, unless the hand beats the blind.
	pub reward_chips: f32,
	/// Paid for each Blue Seal the deck gains in a step, and taken back for
	/// each one it loses.
	pub reward_blue_seal: f32,
	/// Pay the reward of a skipped blind when the next blind is beaten.
	pub reward_skip_deferred: bool,
	/// Subtracted from the reward of every step.
	pub step_cost: f32,
	/// Subtracted from the reward of a joker reorder.
	pub toggle_cost: f32,
	/// Mask [`ACT_REORDER_JOKERS`] where the order of the jokers cannot change
	/// what the next action does (see `order_mask.rs`).
	pub reorder_mask: bool,
	/// Let a pack be skipped where the game refuses the skip (an Arcana or
	/// Spectral pack with an empty hand), which can leave no action at all:
	/// a softlock in the real game. Without it, a run that gets stuck there
	/// ends as a loss.
	pub disable_softlocks: bool,
	/// Show nothing of the cards that lie face down in the hand or among the
	/// jokers but that they are there, and treat such hand cards as having
	/// no rank and no suit in the rule for declared hands. The deck rows of
	/// the observation then hold the draw pile together with the face-down
	/// hand cards and the cards discarded face down.
	///
	/// A face-down joker still takes effect, and these effects stay visible:
	///
	/// - The suits of a Smeared Joker and the face cards of a Pareidolia in
	///   the card rows, unless the joker is debuffed. The game's deck view
	///   counts them.
	/// - Four Fingers, Shortcut and Smeared Joker in the rule for declared
	///   hands and in the hand context, from which the pick masks are
	///   computed. The game names the hand of the selected cards with them,
	///   so it only tells them when a selection differs by them; the hand
	///   context always does.
	/// - The numbers of the run that a joker changed when it was bought. The
	///   observation copies them from the game: the hand size, the hands,
	///   the discards and the joker slots, which the game shows during a
	///   round, and the odds, the debt limit, the interest, the free rerolls,
	///   the reroll cost and the price of a held Planet under Astronomer,
	///   which it does not.
	/// - What a face-up joker's own row counts of the other jokers (Joker
	///   Stencil, Swashbuckler), as on its card in the game.
	/// - In the mask, what the game's buttons tell: whether a face-down
	///   joker can be sold, whether a face-down hand card can take Aura,
	///   whether a joker is left without an edition (The Wheel of Fortune,
	///   Ectoplasm, Hex) and whether a joker slot is free.
	///
	/// A face-down hand card still sorts into the hand by its rank or suit,
	/// as in the game.
	pub hide_face_down: bool,
	/// Keep the script of the episode, see [`BalEnv::script`].
	pub record: bool,
	/// Auto-press `ACT_CASH_OUT` inside [`BalEnv::auto_advance`] whenever
	/// `RoundEval` is reached (non-terminal), skipping inter-round cashout steps.
	pub auto_cashout: bool,
	/// Enable zero-turn masked joker-trigger filters on unused `ACT_JOKER_FRONT + j` IDs.
	pub joker_filters: bool,
}

impl Default for BalConfig {
	fn default() -> Self {
		BalConfig {
			back: Back::Red,
			stake: Stake::White,
			max_steps: 5000,
			reward_blind: 1.0,
			reward_win: 10.0,
			reward_win_log: false,
			endless_ante: 0,
			reward_lose: 0.0,
			reward_lose_partial: true,
			reward_money: false,
			money_per_reward: 15.0,
			reward_best_score: false,
			reward_deckfix: 0.0,
			reward_chips: 0.0,
			reward_blue_seal: 0.0,
			reward_skip_deferred: false,
			step_cost: 0.0,
			toggle_cost: 0.0,
			reorder_mask: false,
			disable_softlocks: false,
			hide_face_down: false,
			record: false,
			auto_cashout: false,
			joker_filters: false,
		}
	}
}

/// What a step did, see [`BalEnv::step_select`]. The flags are 0 or 1.
#[derive(Clone, Copy, Debug, Default)]
pub struct BalStepInfo {
	/// The reward of the step, as the [`BalConfig`] rewards add up.
	pub reward: f32,
	/// The episode is over: the run was won, lost or got stuck.
	pub terminated: u8,
	/// The episode reached [`BalConfig::max_steps`] without ending.
	pub truncated: u8,
	/// The run was won (on a terminal step).
	pub won: u8,
	/// The action or its cards were not allowed, and the game did not
	/// change.
	pub illegal: u8,
	/// The ante after the step.
	pub ante: i32,
	/// The round after the step.
	pub round: i32,
	/// The money after the step, in whole dollars. Negative in debt.
	pub dollars: i32,
	/// The steps of the episode so far, illegal ones included.
	pub steps: i32,
	/// On a terminal step, the chips scored in the run's last round (in the
	/// round that won it, if the run was then lost in Endless Mode); 0 on
	/// any other step.
	pub score: f64,
	/// The dollars the step earned. Spending does not count, and a sale
	/// counts only what the card's sell value had gained.
	pub earned: f32,
	/// The blinds the step beat.
	pub blinds: i32,
	/// The step reordered the jokers where their order cannot change what
	/// the next action does: a reorder [`BalConfig::reorder_mask`] masks.
	pub reorder_unneeded: u8,
	/// The pack skips of the step that only
	/// [`BalConfig::disable_softlocks`] allowed.
	pub softlocks_avoided: i32,
	/// The run ended because no action was left, or none that leaves a pack.
	pub dead_end: i32,
	/// The poker hand the step played, as the game named it (its position in
	/// `HandType::ALL`); `-1` if it played none.
	pub hand_played: i32,
	/// The Blue Seals in the deck after the step.
	pub blue_seals: i32,
	/// The number of cards the step played; 0 if it played no hand, like the
	/// three counts below.
	pub played_cards: i32,
	/// How many of the played cards score.
	pub played_scoring: i32,
	/// The Blue Seal cards that were in the hand before the play.
	pub blue_held: i32,
	/// How many of those were played.
	pub blue_played: i32,
	/// The hand a play declared (12 for [`ACT_PLAY`]); `-1` on a step that
	/// played none.
	pub hs_declared: i32,
	/// The score of the hand the step played; 0 if it played none.
	pub hand_score: f64,
	/// The bits of card entropy by which the deck fell below the episode's
	/// lowest at a round start this step, paid or not; 0 otherwise.
	pub deck_drop: f32,
	/// A round started this step (its first hand was drawn), and
	/// `deck_metrics` holds the deck at that point.
	pub round_start: u8,
	/// At a round start, the deck's rank, suit and card entropy and its
	/// unreachable cards ([`DeckMetrics`]); 0 on any other step.
	pub deck_metrics: [f32; 4],
	/// Bitmask of verified positive mechanic triggers on this step (bits 0..4:
	/// DNA quality clone, Red Card non-softlock pack skip, Ceremonial Dagger
	/// slice, Trading Card non-precious destroy, Sixth Sense spectral destroy,
	/// Square, Faceless, To-Do List, Runner, Hit the Road, Castle, Wee,
	/// Luchador active-boss sell, and Blueprint/Brainstorm utility copies).
	pub mech_flags: u16,
}

/// Verified mechanic trigger bitmask flags for [`BalStepInfo::mech_flags`].
pub const MECH_FLAG_DNA: u16 = 1 << 0;
pub const MECH_FLAG_RED_CARD: u16 = 1 << 1;
pub const MECH_FLAG_CEREMONIAL: u16 = 1 << 2;
pub const MECH_FLAG_TRADING: u16 = 1 << 3;
pub const MECH_FLAG_SIXTH_SENSE: u16 = 1 << 4;
pub const MECH_FLAG_SQUARE: u16 = 1 << 5;
pub const MECH_FLAG_FACELESS: u16 = 1 << 6;
pub const MECH_FLAG_TODO_LIST: u16 = 1 << 7;
pub const MECH_FLAG_RUNNER: u16 = 1 << 8;
pub const MECH_FLAG_HIT_ROAD: u16 = 1 << 9;
pub const MECH_FLAG_CASTLE: u16 = 1 << 10;
pub const MECH_FLAG_WEE: u16 = 1 << 11;
pub const MECH_FLAG_LUCHADOR: u16 = 1 << 12;
pub const MECH_FLAG_BP_UTIL: u16 = 1 << 13;

/// One environment: a game, and the rewards and the episode around it.
#[derive(Clone)]
pub struct BalEnv {
	cfg: BalConfig,
	g: Game,
	steps: i32,
	endless: bool,
	win_score: f64,
	/// The episode's best hand score so far (`reward_best_score`).
	best_score: f64,
	/// The deck's lowest card entropy at a round start this episode (from its
	/// deck at reset), and the round it was last measured at.
	deck_ent_min: f64,
	deck_round: i32,
	/// The jokers were reordered since the last other action: one reorder
	/// per decision.
	jokers_reordered: bool,
	/// Bitmask of jokers whose filter is active for the next Play/Discard.
	active_joker_filters: u32,
	/// Number of joker-filter toggles taken since the last Play/Discard.
	filter_steps_this_hand: u8,
	skips_pending: i32,
	blue_seals: i32,
	earned: f64,
	softlocks: i32,
	start: Option<Arc<StartPoint>>,
	start_reseed: bool,
	episode_start: i32,
	script: String,
	core_cache: CoreCtx,
	preview_cache: Vec<BuildPreview>,
	/// Cached legality mask + `triggerable_mask` for unchanged state after `auto_advance`.
	cached_mask: Option<[u8; N_ACTIONS]>,
}

/// A selection: its verb, and its cards in pick order after the forced ones.
type Selection<'a> = (usize, &'a [usize]);

fn needs_target(card: &Card) -> bool {
	card.kind.is_consumable() && consumables::targets(card.kind).is_some()
}

fn mask_of_slice(order: &[usize]) -> CardMask {
	let mut m = CardMask::EMPTY;
	for &i in order {
		m.insert(i);
	}
	m
}

fn simple_action(a: usize) -> Option<Action> {
	match a {
		ACT_SELECT_BLIND => Some(Action::SelectBlind),
		ACT_SKIP_BLIND => Some(Action::SkipBlind),
		ACT_REROLL_BOSS => Some(Action::RerollBoss),
		ACT_CASH_OUT => Some(Action::CashOut),
		ACT_END_SHOP => Some(Action::EndShop),
		ACT_REROLL => Some(Action::Reroll),
		ACT_SKIP_PACK => Some(Action::SkipPack),
		_ => None,
	}
}

fn decode_non_select_action(a: usize) -> Option<Action> {
	if let Some(act) = simple_action(a) {
		return Some(act);
	}
	if (ACT_BUY..ACT_BUY + MAX_SHOP).contains(&a) {
		Some(Action::BuyShopCard(num::byte(a - ACT_BUY)))
	} else if (ACT_BUY_USE..ACT_BUY_USE + MAX_SHOP).contains(&a) {
		Some(Action::BuyAndUse {
			index: num::byte(a - ACT_BUY_USE),
			targets: CardMask::EMPTY,
		})
	} else if (ACT_REDEEM..ACT_REDEEM + MAX_VOUCH).contains(&a) {
		Some(Action::RedeemVoucher(num::byte(a - ACT_REDEEM)))
	} else if (ACT_OPEN..ACT_OPEN + MAX_BOOST).contains(&a) {
		Some(Action::OpenBooster(num::byte(a - ACT_OPEN)))
	} else if (ACT_PICK..ACT_PICK + MAX_PACK).contains(&a) {
		Some(Action::PickPackCard {
			index: num::byte(a - ACT_PICK),
			targets: CardMask::EMPTY,
		})
	} else if (ACT_SELL_JOKER..ACT_SELL_JOKER + MAX_JOKERS).contains(&a) {
		Some(Action::SellJoker(num::byte(a - ACT_SELL_JOKER)))
	} else if (ACT_SELL_CONS..ACT_SELL_CONS + MAX_CONS).contains(&a) {
		Some(Action::SellConsumable(num::byte(a - ACT_SELL_CONS)))
	} else if (ACT_USE_CONS..ACT_USE_CONS + MAX_CONS).contains(&a) {
		Some(Action::UseConsumable {
			index: num::byte(a - ACT_USE_CONS),
			targets: CardMask::EMPTY,
		})
	} else {
		None
	}
}

impl BalEnv {
	/// An environment with the options `cfg`. Its game is a placeholder
	/// until the first [`reset`](Self::reset).
	#[must_use]
	pub fn new(cfg: BalConfig) -> BalEnv {
		let mut g = Game::new_run("11111111", cfg.back, cfg.stake);
		g.set_tracing(false);
		g.setup.endless = cfg.endless_ante > 8;
		let mut env = BalEnv {
			cfg,
			g,
			steps: 0,
			endless: false,
			win_score: 0.0,
			best_score: 0.0,
			deck_ent_min: 0.0,
			deck_round: -1,
			jokers_reordered: false,
			active_joker_filters: 0,
			filter_steps_this_hand: 0,
			skips_pending: 0,
			blue_seals: 0,
			earned: 0.0,
			softlocks: 0,
			start: None,
			start_reseed: true,
			episode_start: -1,
			script: String::new(),
			core_cache: CoreCtx::default(),
			preview_cache: Vec::new(),
			cached_mask: None,
		};
		env.refresh_core();
		env
	}

	/// [`reset`](Self::reset) with the seed that `RLBalatro` derives from
	/// `seed_index`: eight seed characters.
	pub fn reset_index(&mut self, seed_index: u64) {
		self.reset(&seed_from_index(seed_index));
	}

	/// Starts an episode: a new run of the configured deck and stake with
	/// the seed `seed`, or a copy of the start point's game (see
	/// [`set_start`](Self::set_start)). The environment then takes the steps
	/// that need no decision.
	///
	/// # Panics
	///
	/// Panics if the game takes `seed` and it is longer than
	/// [`MAX_SEED_LEN`](crate::MAX_SEED_LEN) bytes.
	pub fn reset(&mut self, seed: &str) {
		if let Some(ref sp) = self.start {
			self.g.clone_from(&sp.game);
			if self.start_reseed {
				if sp.script.is_empty() {
					self.g.resample_hidden(seed);
				} else {
					self.g.rng.reseed(seed);
				}
			}
			self.episode_start = sp.id;
		} else {
			self.g = Game::new_run(seed, self.cfg.back, self.cfg.stake);
			self.episode_start = -1;
		}
		self.g.set_tracing(false);
		self.g.setup.endless = self.cfg.endless_ante > 8;
		self.steps = 0;
		self.endless = self.start.is_some() && self.g.run_won() && self.cfg.endless_ante > 8;
		self.jokers_reordered = false;
		self.active_joker_filters = 0;
		self.filter_steps_this_hand = 0;
		self.win_score = 0.0;
		self.best_score = 0.0;
		self.blue_seals = self.count_blue_seals();
		self.skips_pending = 0;
		self.script.clear();
		self.preview_cache.clear();
		if let Some(ref sp) = self.start {
			if self.cfg.record {
				self.script.clone_from(&sp.script);
			}
			if self.start_reseed {
				self.record(Step::Reseed(seed));
			}
		} else if self.cfg.record {
			let header = Header {
				seed,
				back: self.cfg.back,
				stake: self.cfg.stake,
			};
			writeln!(self.script, "{header}").expect("a String takes every write");
		}
		let mut unused = BalStepInfo::default();
		self.auto_advance(&mut unused);
		self.show_forced_cards();
		self.deck_ent_min = deck_metrics(&self.g).idol_entropy;
		self.deck_round = if self.g.flow.state == State::SelectingHand {
			self.g.run.round
		} else {
			-1
		};
		self.refresh_core();
		self.cached_mask = None;
	}

	fn refresh_core(&mut self) {
		self.cached_mask = None;
		if self.cfg.joker_filters && self.active_joker_filters != 0 {
			if let Some(cf) = combined_active_filter(
				&self.g,
				self.active_joker_filters,
				self.cfg.hide_face_down,
			) && cf.mode == FilterMode::Play
			{
				self.core_cache =
					core_ctx_filtered(&self.g, self.cfg.hide_face_down, cf.elig, cf.lo, cf.hi);
				return;
			}
		}
		self.core_cache = core_ctx(&self.g, self.cfg.hide_face_down);
	}

	/// Loads an externally constructed [`Game`] directly (e.g., from a state dump),
	/// resetting transient episode counters and refreshing cached hand/rule state.
	pub fn load_game(&mut self, mut g: Game, auto_advance: bool) {
		g.set_tracing(false);
		g.setup.endless = self.cfg.endless_ante > 8;
		self.g = g;
		self.episode_start = -1;
		self.steps = 0;
		self.endless = self.g.run_won() && self.cfg.endless_ante > 8;
		self.jokers_reordered = false;
		self.active_joker_filters = 0;
		self.filter_steps_this_hand = 0;
		self.win_score = 0.0;
		self.best_score = 0.0;
		self.blue_seals = self.count_blue_seals();
		self.skips_pending = 0;
		self.earned = 0.0;
		self.softlocks = 0;
		self.script.clear();
		self.preview_cache.clear();
		if auto_advance {
			let mut unused = BalStepInfo::default();
			self.auto_advance(&mut unused);
		}
		self.show_forced_cards();
		self.deck_ent_min = deck_metrics(&self.g).idol_entropy;
		self.deck_round = if self.g.flow.state == State::SelectingHand {
			self.g.run.round
		} else {
			-1
		};
		self.refresh_core();
	}

	/// Clones this environment (clearing any script trace) and optionally
	/// resamples hidden state (`resample_hidden`) for determinized lookahead.
	#[must_use]
	pub fn clone_resampled(&self, resample_seed: Option<u64>) -> Self {
		let mut out = self.clone();
		out.script.clear();
		if let Some(idx) = resample_seed {
			out.g.resample_hidden(&seed_from_index(idx));
			out.refresh_core();
		}
		out.cached_mask = None;
		out
	}

	/// Overwrites this environment from `src`, optionally resampling hidden state
	/// and re-checking endless / step limits from this env's config.
	pub fn set_from_clone(&mut self, src: &Self, resample_seed: Option<u64>) {
		let cfg = self.cfg.clone();
		*self = src.clone();
		self.cfg = cfg;
		self.cfg.back = src.g.setup.back;
		self.cfg.stake = src.g.setup.stake;
		self.g.setup.endless = self.cfg.endless_ante > 8;
		self.endless = self.g.run_won() && self.cfg.endless_ante > 8;
		self.script.clear();
		if let Some(idx) = resample_seed {
			self.g.resample_hidden(&seed_from_index(idx));
			self.refresh_core();
		}
		self.cached_mask = None;
	}

	/// Snapshot status tuple `(state_name, ante, round, chips, blind_chips, run_won, is_terminal)`.
	#[must_use]
	pub fn status_tuple(&self) -> (&'static str, i32, i32, f64, f64, bool, bool) {
		let st = match self.g.flow.state {
			State::SelectingHand => "SelectingHand",
			State::Shop => "Shop",
			State::BlindSelect => "BlindSelect",
			State::RoundEval => "RoundEval",
			State::GameOver => "GameOver",
			s if s.is_pack() => "Pack",
			_ => "Other",
		};
		(
			st,
			self.g.run.ante,
			self.g.run.round,
			self.g.round.chips,
			self.g.blind.chips,
			self.g.run_won(),
			self.g.is_terminal(),
		)
	}

	/// Whether the order of the jokers may change what the next action does:
	/// where it cannot, [`BalConfig::reorder_mask`] masks
	/// [`ACT_REORDER_JOKERS`].
	#[must_use]
	pub fn reorder_may_matter(&self) -> bool {
		order_may_matter(&self.g)
	}

	/// The deck and the stake of the new runs that later resets start.
	pub fn set_deck(&mut self, back: Back, stake: Stake) {
		self.cfg.back = back;
		self.cfg.stake = stake;
	}

	/// Toggles [`BalConfig::auto_cashout`] for subsequent steps.
	pub fn set_auto_cashout(&mut self, on: bool) {
		self.cfg.auto_cashout = on;
		self.cached_mask = None;
	}

	/// Sets [`BalConfig::reward_deckfix`] for later steps.
	///
	/// # Errors
	///
	/// Fails, and changes nothing, for a negative or non-finite reward.
	pub fn set_reward_deckfix(&mut self, per_bit: f32) -> Result<(), &'static str> {
		if !(per_bit.is_finite() && per_bit >= 0.0) {
			return Err("reward_deckfix must be finite and >= 0");
		}
		self.cfg.reward_deckfix = per_bit;
		Ok(())
	}

	/// The deck's card entropy now, and its lowest at a round start this
	/// episode (see [`BalConfig::reward_deckfix`]).
	#[must_use]
	pub fn deck_entropy(&self) -> (f64, f64) {
		(deck_metrics(&self.g).idol_entropy, self.deck_ent_min)
	}

	/// Sets [`BalConfig::reward_best_score`] for later steps.
	///
	/// # Errors
	///
	/// Fails, and changes nothing, when turning it on with `reward_money`
	/// set.
	pub fn set_reward_best_score(&mut self, on: bool) -> Result<(), &'static str> {
		if on && self.cfg.reward_money {
			return Err("reward_best_score and reward_money are exclusive");
		}
		self.cfg.reward_best_score = on;
		Ok(())
	}

	/// Makes later resets start from a copy of `start`'s game, which keeps
	/// its own deck and stake; `None` goes back to new runs.
	///
	/// With `reseed`, a reset then restarts the game's random streams from
	/// its seed. Nothing already dealt is dealt again: a start point inside
	/// a round keeps its hand and the order of its draw pile, so the cards
	/// drawn until the round ends are the recorded ones under every seed.
	/// Without `reseed`, the episode replays the recorded run's randomness.
	pub fn set_start(&mut self, start: Option<Arc<StartPoint>>, reseed: bool) {
		self.start = start;
		self.start_reseed = reseed;
	}

	/// The [`StartPoint::id`] the episode started from, or `-1` for a new
	/// run.
	#[must_use]
	pub fn episode_start(&self) -> i32 {
		self.episode_start
	}

	/// The script of the episode so far if [`BalConfig::record`] is set, and
	/// the empty string otherwise: [`load_starts`] replays it to this game.
	#[must_use]
	pub fn script(&self) -> &str {
		&self.script
	}

	/// The game being played.
	#[must_use]
	pub fn game(&self) -> &Game {
		&self.g
	}

	/// At a round start (the first hand drawn), writes the deck's metrics to
	/// `info` and pays [`BalConfig::reward_deckfix`] per bit its card entropy
	/// fell below the episode's lowest, which then moves down.
	fn deckfix_round_start(&mut self, info: &mut BalStepInfo) {
		if info.terminated != 0
			|| self.g.flow.state != State::SelectingHand
			|| self.g.run.round == self.deck_round
		{
			return;
		}
		self.deck_round = self.g.run.round;
		let m = deck_metrics(&self.g);
		info.round_start = 1;
		info.deck_metrics = [
			num::feat(m.rank_entropy),
			num::feat(m.suit_entropy),
			num::feat(m.idol_entropy),
			num::feat(m.unreachable),
		];
		if m.idol_entropy < self.deck_ent_min - 1e-9 {
			let drop = num::feat(self.deck_ent_min - m.idol_entropy);
			info.deck_drop = drop;
			if self.cfg.reward_deckfix != 0.0 {
				info.reward += self.cfg.reward_deckfix * drop;
			}
			self.deck_ent_min = m.idol_entropy;
		}
	}

	fn count_blue_seals(&self) -> i32 {
		num::id(
			self.g
				.areas
				.playing_cards()
				.filter(|c| c.seal == Some(Seal::Blue))
				.count(),
		)
	}

	fn hands_available(&self) -> u32 {
		let mut av = 0u32;
		for h in 0..=HS_ANY {
			let (cm, stop) = core_rule(&self.core_cache, h, self.core_cache.forced);
			if cm != 0 || stop {
				av |= 1u32 << h;
			}
		}
		av
	}

	fn mask(&self, m: &mut [u8]) {
		if let Some(cm) = self.cached_mask {
			m[..N_ACTIONS].copy_from_slice(&cm);
			return;
		}
		m[..N_ACTIONS].fill(0);
		if self.is_env_terminal() {
			return;
		}
		let st = self.g.flow.state;
		let nh = self.g.areas.hand.cards.len().min(MAX_HAND);
		let hand_state = st == State::SelectingHand || st.is_pack();
		let active_cf = if self.cfg.joker_filters && self.active_joker_filters != 0 {
			combined_active_filter(&self.g, self.active_joker_filters, self.cfg.hide_face_down)
		} else {
			None
		};
		if st == State::SelectingHand {
			let av = if nh > 0 { self.hands_available() } else { 0 };
			let allow_play = active_cf.is_none_or(|cf| cf.mode == FilterMode::Play);
			let allow_disc = active_cf.is_none_or(|cf| cf.mode == FilterMode::Discard);
			let ht_mask = active_cf.map_or(u16::MAX, |cf| cf.ht_mask);
			m[ACT_PLAY] =
				u8::from(allow_play && ((ht_mask >> HS_ANY) & 1 != 0) && ((av >> HS_ANY) & 1 != 0));
			for h in 0..N_HANDS - 1 {
				m[ACT_PLAY_HAND + h] =
					u8::from(allow_play && ((ht_mask >> h) & 1 != 0) && ((av >> h) & 1 != 0));
			}
			m[ACT_DISCARD] = u8::from(allow_disc && nh > 0 && self.g.round.discards_left > 0.0);
			if self.cfg.joker_filters {
				let tm = triggerable_mask(
					&self.g,
					self.active_joker_filters,
					self.filter_steps_this_hand,
					self.cfg.hide_face_down,
				);
				let nj = self.g.areas.jokers.len().min(MAX_JOKERS);
				for j in 0..nj {
					if ((tm >> j) & 1) != 0 {
						m[ACT_JOKER_FRONT + j] = 1;
					}
				}
			}
		}
		if st == State::BlindSelect {
			m[ACT_SELECT_BLIND] = 1;
			let can_skip = matches!(
				self.g.blind_select.on_deck,
				Some(BlindSlot::Small | BlindSlot::Big)
			) && self
				.g
				.blind_select
				.on_deck
				.and_then(|s| self.g.blind_select.skip_tags.of(s))
				.is_some();
			m[ACT_SKIP_BLIND] = u8::from(can_skip);
			m[ACT_REROLL_BOSS] = u8::from(self.g.check(Action::RerollBoss).is_ok());
		}
		if st == State::RoundEval {
			m[ACT_CASH_OUT] = u8::from(self.g.check(Action::CashOut).is_ok());
		}
		if st == State::Shop {
			self.mask_shop(m);
		}
		if st.is_pack() {
			self.mask_pack(st, m);
		}
		if active_cf.is_none() {
			let nj = self.g.areas.jokers.len().min(MAX_JOKERS);
			for i in 0..nj {
				m[ACT_SELL_JOKER + i] =
					u8::from(self.g.check(Action::SellJoker(num::byte(i))).is_ok());
			}
			let can_reorder_state =
				matches!(st, State::SelectingHand | State::Shop | State::BlindSelect) || st.is_pack();
			m[ACT_REORDER_JOKERS] = u8::from(
				!self.jokers_reordered
					&& nj >= 2
					&& can_reorder_state
					&& (!self.cfg.reorder_mask || order_may_matter(&self.g)),
			);
			for (i, c) in self.g.areas.consumables.iter().take(MAX_CONS).enumerate() {
				m[ACT_SELL_CONS + i] =
					u8::from(self.g.check(Action::SellConsumable(num::byte(i))).is_ok());
				let usable = if hand_state && needs_target(c) {
					self.target_feasible(c)
				} else {
					self.g
						.check(Action::UseConsumable {
							index: num::byte(i),
							targets: CardMask::EMPTY,
						})
						.is_ok()
				};
				m[ACT_USE_CONS + i] = u8::from(usable);
			}
		}
	}

	fn mask_shop(&self, m: &mut [u8]) {
		m[ACT_END_SHOP] = 1;
		m[ACT_REROLL] = u8::from(self.g.check(Action::Reroll).is_ok());
		for i in 0..self.g.areas.shop_jokers.len().min(MAX_SHOP) {
			let idx = num::byte(i);
			m[ACT_BUY + i] = u8::from(self.g.check(Action::BuyShopCard(idx)).is_ok());
			m[ACT_BUY_USE + i] = u8::from(
				self.g
					.check(Action::BuyAndUse {
						index: idx,
						targets: CardMask::EMPTY,
					})
					.is_ok(),
			);
		}
		for i in 0..self.g.areas.shop_vouchers.len().min(MAX_VOUCH) {
			m[ACT_REDEEM + i] = u8::from(self.g.check(Action::RedeemVoucher(num::byte(i))).is_ok());
		}
		for i in 0..self.g.areas.shop_boosters.len().min(MAX_BOOST) {
			m[ACT_OPEN + i] = u8::from(self.g.check(Action::OpenBooster(num::byte(i))).is_ok());
		}
	}

	fn mask_pack(&self, st: State, m: &mut [u8]) {
		for (i, c) in self.g.areas.pack_cards.iter().take(MAX_PACK).enumerate() {
			let ok = match c {
				AnyCard::Card(cc) if needs_target(cc) => self.target_feasible(cc),
				AnyCard::Card(cc) if cc.kind.is_consumable() => {
					consumables::can_use_consumable(
						st,
						&self.g.areas,
						&self.g.history,
						cc.kind,
						Area::PackCards,
						CardMask::EMPTY,
					) && (cc.kind != Kind::Spectral(Spectral::Ankh) || self.g.areas.joker_room())
				}
				AnyCard::Card(Card {
					kind: Kind::Joker(_),
					core,
					..
				}) => core.edition == Some(Edition::Negative) || self.g.areas.joker_room(),
				AnyCard::Card(_) | AnyCard::Playing(_) => true,
			};
			m[ACT_PICK + i] = u8::from(ok);
		}
		let can_skip = self.g.check(Action::SkipPack).is_ok()
			|| (self.cfg.disable_softlocks && skip_refused(&self.g));
		m[ACT_SKIP_PACK] = u8::from(can_skip);
	}

	fn target_ok(&self, card: &Card, hand_idx: usize) -> bool {
		card.kind != Kind::Spectral(Spectral::Aura)
			|| self.g.areas.hand.cards[hand_idx].core.edition.is_none()
	}

	fn target_feasible(&self, card: &Card) -> bool {
		let Some(hl) = consumables::targets(card.kind) else {
			return false;
		};
		let nh = self.g.areas.hand.cards.len().min(MAX_HAND);
		let (lo, hi) = (hl.min, hl.max);
		let (mut ok, mut forced) = (0usize, 0usize);
		for i in 0..nh {
			let f = self.g.areas.hand.cards[i].forced.is_locked();
			if f && !self.target_ok(card, i) {
				return false;
			}
			forced += usize::from(f);
			ok += usize::from(self.target_ok(card, i));
		}
		ok >= lo && forced <= hi && lo <= hi
	}

	/// For selection verb `v` under the mask `m`: the fewest and the most
	/// cards to pick, and the cards that can be picked first.
	fn select_spec(&self, v: usize, m: &[u8]) -> (i32, i32, u32) {
		if v >= N_SEL_VERBS || self.is_env_terminal() {
			return (0, -1, 0);
		}
		let a = sel_verb_action(v);
		if m[a] == 0 {
			return (0, -1, 0);
		}
		if v == SEL_VERB_REORDER_JOKERS {
			let nj = self.g.areas.jokers.len().min(MAX_JOKERS);
			let k = num::id(nj.min(MAX_PICKS));
			let elig = if nj >= 32 { u32::MAX } else { (1u32 << nj) - 1 };
			return (k, k, elig);
		}
		let hc = &self.g.areas.hand.cards;
		let nh = hc.len().min(MAX_HAND);
		let mut tgt_card: Option<&Card> = None;
		let (mut lo, mut hi): (i32, i32) =
			if (SEL_VERB_USE_CONS..SEL_VERB_PICK + MAX_PACK).contains(&v) {
				let card_opt = if v < SEL_VERB_PICK {
					self.g.areas.consumables.get(v - SEL_VERB_USE_CONS)
				} else {
					self.g
						.areas
						.pack_cards
						.get(v - SEL_VERB_PICK)
						.and_then(AnyCard::as_card)
				};
				let Some(c) = card_opt else {
					return (0, -1, 0);
				};
				let Some(hl) = consumables::targets(c.kind) else {
					return (0, -1, 0);
				};
				tgt_card = Some(c);
				(num::id(hl.min), num::id(hl.max))
			} else {
				(1, num::id(nh.min(MAX_PICKS)))
			};
		let mut forced = 0i32;
		let mut fbits = 0u32;
		let mut eligible = 0u32;
		for (i, pc) in hc.iter().take(nh).enumerate() {
			if pc.forced.is_locked() {
				forced += 1;
				fbits |= 1u32 << i;
			} else if tgt_card.is_none_or(|c| self.target_ok(c, i)) {
				eligible |= 1u32 << i;
			}
		}
		if let Some(ht) = hand_verb_target(v) {
			let (cm, _) = core_rule(&self.core_cache, ht, fbits);
			eligible = cm;
		}
		if self.cfg.joker_filters
			&& self.active_joker_filters != 0
			&& (v == SEL_VERB_PLAY || v == SEL_VERB_DISCARD || v >= SEL_VERB_PLAY_HAND)
			&& let Some(cf) =
				combined_active_filter(&self.g, self.active_joker_filters, self.cfg.hide_face_down)
		{
			if v == SEL_VERB_DISCARD {
				if cf.mode == FilterMode::Discard {
					eligible &= cf.elig & !fbits;
					lo = lo.max(cf.lo);
					hi = hi.min(cf.hi);
				} else {
					return (0, -1, 0);
				}
			} else if cf.mode == FilterMode::Play {
				eligible &= cf.elig & !fbits;
				lo = lo.max(cf.lo);
				hi = hi.min(cf.hi);
			} else {
				return (0, -1, 0);
			}
		}
		lo = (lo - forced).max(0);
		let elig_cnt = eligible.count_ones().cast_signed();
		hi = (hi - forced).min(elig_cnt);
		if hi < lo {
			(0, -1, 0)
		} else {
			(lo, hi, eligible)
		}
	}

	fn sel_specs(&self, m: &[u8], out: &mut [i32]) {
		for v in 0..N_SEL_VERBS {
			let (lo, hi, el) = self.select_spec(v, m);
			out[v * 3] = lo;
			out[v * 3 + 1] = hi;
			out[v * 3 + 2] = i32::from_ne_bytes(el.to_ne_bytes());
		}
	}

	/// The rule that [`step_select`](Self::step_select) checks every pick
	/// of selection verb `v` with: the cards that may be picked next, as a
	/// bit set, and whether the picks may stop here.
	///
	/// `lo`, `hi` and `elig` are the verb's row of the selection specs (see
	/// [`write_all_obs`](Self::write_all_obs)), `prefix` is the bit set of
	/// the forced cards and the cards picked so far, and `npicks` is the
	/// number of cards picked so far.
	#[must_use]
	pub fn pick_rule(
		&self, v: usize, lo: i32, hi: i32, elig: u32, prefix: u32, npicks: i32,
	) -> (u32, bool) {
		if let Some(ht) = hand_verb_target(v) {
			return core_rule(&self.core_cache, ht, prefix);
		}
		let cards = if npicks < hi { elig & !prefix } else { 0 };
		let stop = npicks >= lo;
		(cards, stop)
	}

	/// Writes what a policy reads of the game:
	///
	/// - `obs_out`: the observation, [`OBS_SIZE`] floats in the groups of
	///   [`OBS_GROUPS`];
	/// - `sel_out`: the selection observation, [`SEL_F`] floats;
	/// - `mask_out`: for each of the [`N_ACTIONS`] actions, 1 if it is legal
	///   and 0 if not (all 0 once the episode is over);
	/// - `specs_out`: three ints for each of the [`N_SEL_VERBS`] selection
	///   verbs (see [`sel_verb_index`]): the fewest and the most cards to
	///   pick, and the bit set of the cards that can be picked first (hand
	///   positions, or joker positions for [`ACT_REORDER_JOKERS`]). The most
	///   is `-1` for a verb that is not legal or takes no cards. Forced
	///   cards are always part of a selection and are not picked;
	/// - `hctx_out`: the hand context, [`HS_CTX`] ints.
	///
	/// # Panics
	///
	/// Panics if a slice is shorter than that.
	/// Writes up to [`MAX_COMBAT_ARMS`] enumerated Play/Discard arms and their
	/// [`COMBAT_ARM_F`] physics/risk features into the caller slices when
	/// `State::SelectingHand` is active, returning the valid arm count (`0` otherwise).
	#[expect(clippy::too_many_arguments, reason = "writes 6 parallel combat-arm arrays")]
	pub fn write_combat_arms(
		&self, arm_masks: &mut [i32], arm_is_discard: &mut [u8], arm_actions: &mut [i32],
		arm_picks: &mut [i32], arm_feats: &mut [f32], arm_valid: &mut [u8],
	) -> usize {
		let mut m = [0u8; N_ACTIONS];
		self.mask(&mut m);
		combat_arms::write_combat_arms_for_game(
			&self.g,
			&m,
			self.cfg.hide_face_down,
			arm_masks,
			arm_is_discard,
			arm_actions,
			arm_picks,
			arm_feats,
			arm_valid,
		)
	}

	pub fn write_all_obs(
		&mut self, obs_out: &mut [f32], sel_out: &mut [f32], mask_out: &mut [u8],
		specs_out: &mut [i32], hctx_out: &mut [i32],
	) {
		self.mask(mask_out);
		let (j_trig, j_act) = if self.cfg.joker_filters && self.g.flow.state == State::SelectingHand
		{
			let mut tm = 0u32;
			for j in 0..MAX_JOKERS {
				if mask_out[ACT_JOKER_FRONT + j] != 0 {
					tm |= 1u32 << j;
				}
			}
			(tm, self.active_joker_filters)
		} else {
			(0, 0)
		};
		let core_ref = (self.g.flow.state == State::SelectingHand).then_some(&self.core_cache);
		write_obs_with_cache(
			&mut self.g,
			self.cfg.hide_face_down,
			self.cfg.reward_best_score.then_some(self.best_score),
			self.jokers_reordered,
			j_trig,
			j_act,
			core_ref,
			&mut self.preview_cache,
			obs_out,
		);
		write_obs_selection(&self.g, sel_out);
		self.sel_specs(mask_out, specs_out);
		write_hand_ctx(&self.g, &self.core_cache, hctx_out);
	}

	#[must_use]
	fn is_env_terminal(&self) -> bool {
		if self.g.flow.phase == Phase::GameOver {
			return true;
		}
		if self.g.run_won() && self.g.flow.state == State::RoundEval && self.cfg.endless_ante <= 8 {
			return true;
		}
		if !self.cfg.disable_softlocks && self.g.is_stuck() {
			return true;
		}
		false
	}

	fn dead_end(&self) -> bool {
		if self.is_env_terminal() {
			return false;
		}
		let mut m = [0u8; N_ACTIONS];
		self.mask(&mut m);
		let any = m.iter().any(|&x| x != 0);
		let pick = m[ACT_PICK..ACT_PICK + MAX_PACK].iter().any(|&x| x != 0);
		!any || (self.g.flow.state.is_pack() && !pick && m[ACT_SKIP_PACK] == 0)
	}

	fn record(&mut self, step: Step<'_>) {
		if self.cfg.record {
			writeln!(self.script, "{step}").expect("a String takes every write");
		}
	}

	fn exec_action(&mut self, act: Action) -> bool {
		let mut base_sale = 0.0;
		match act {
			Action::SellJoker(i) => {
				if let Some(c) = self.g.areas.jokers.get(usize::from(i)) {
					base_sale = (c.core.sell_cost - c.ab.extra_value).max(0.0);
				}
			}
			Action::SellConsumable(i) => {
				if let Some(c) = self.g.areas.consumables.get(usize::from(i)) {
					base_sale = (c.core.sell_cost - c.ab.extra_value).max(0.0);
				}
			}
			_ => {}
		}
		let before = self.g.run.earned;
		let forced = act == Action::SkipPack && self.cfg.disable_softlocks && skip_refused(&self.g);
		let step = if forced {
			Step::ForcedSkip
		} else {
			Step::Act(act)
		};
		let ok = step.apply(&mut self.g);
		if ok {
			self.record(step);
			self.refresh_core();
		}
		self.cached_mask = None;
		if ok && act == Action::SkipBlind {
			self.skips_pending += 1;
		}
		if ok && forced {
			self.softlocks += 1;
		}
		let gain = self.g.run.earned - before;
		self.earned += gain - gain.min(base_sale);
		ok
	}

	fn blind_beaten(&mut self, info: &mut BalStepInfo) {
		info.blinds += 1;
		let extra_skips = if self.cfg.reward_skip_deferred {
			self.skips_pending
		} else {
			0
		};
		let paid = self.cfg.reward_blind * num::feat(f64::from(1 + extra_skips));
		self.skips_pending = 0;
		if !self.cfg.reward_money && !self.cfg.reward_best_score {
			info.reward += paid;
		}
	}

	fn auto_advance(&mut self, info: &mut BalStepInfo) {
		for _ in 0..64 {
			if self.is_env_terminal() {
				return;
			}
			if self.g.run_won() && self.g.flow.state == State::RoundEval && !self.endless {
				return;
			}
			let mut m = [0u8; N_ACTIONS];
			self.mask(&mut m);
			// Pause whenever more than one action is legal (including RoundEval and Boss
			// BlindSelect when the player can use consumables, sell, or reorder jokers),
			// and auto-advance only when a single parameter-free action is forced.
			let mut only = None;
			let mut n = 0usize;
			for (a, &ok) in m.iter().enumerate() {
				if ok != 0 {
					only = Some(a);
					n += 1;
				}
			}
			let next_act = if self.cfg.auto_cashout
				&& self.g.flow.state == State::RoundEval
				&& !self.g.run_won()
				&& m[ACT_CASH_OUT] != 0
			{
				Some(Action::CashOut)
			} else if n == 1
				&& let Some(a) = only
				&& sel_verb_index(a).is_none()
			{
				simple_action(a)
			} else {
				None
			};
			let Some(act) = next_act else {
				self.cached_mask = Some(m);
				return;
			};
			let prev_state = self.g.flow.state;
			if !self.exec_action(act) {
				info.illegal = 1;
				return;
			}
			self.jokers_reordered = false;
			if self.g.flow.state == State::RoundEval && prev_state != State::RoundEval {
				self.blind_beaten(info);
			}
		}
	}

	/// Takes `action` and then the steps that need no decision.
	///
	/// A selection verb (see [`sel_verb_index`]) takes `cards`: hand
	/// positions in pick order, or joker positions for
	/// [`ACT_REORDER_JOKERS`], each allowed by
	/// [`pick_rule`](Self::pick_rule) after the ones before it. The forced
	/// cards are always included and are not listed. Any other action
	/// ignores `cards`.
	///
	/// An action that the mask does not allow, or cards that the rule does
	/// not allow, change nothing but the step count: the step is `illegal`.
	/// After a step that ends the episode, call [`reset`](Self::reset).
	pub fn step_select(&mut self, action: i32, cards: &[i32]) -> BalStepInfo {
		let mut m = [0u8; N_ACTIONS];
		self.mask(&mut m);
		let Some(a) = usize::try_from(action)
			.ok()
			.filter(|&a| a < N_ACTIONS && m[a] != 0)
		else {
			return self.finish_step(None);
		};
		let Some(v) = sel_verb_index(a) else {
			return self.finish_step(Some((a, None)));
		};
		let (lo, hi, elig) = self.select_spec(v, &m);
		if hi < 0 {
			return self.finish_step(Some((a, None)));
		}
		let mut order: Vec<usize> = Vec::with_capacity(MAX_PICKS);
		let hc_len = self.g.areas.hand.cards.len().min(MAX_HAND);
		if a != ACT_REORDER_JOKERS {
			for (i, pc) in self.g.areas.hand.cards.iter().enumerate().take(hc_len) {
				if pc.forced.is_locked() {
					order.push(i);
				}
			}
		}
		let mut prefix = 0u32;
		for &c in &order {
			prefix |= 1u32 << c;
		}
		let mut ok = cards.len() <= MAX_PICKS;
		for (k, &c_i32) in cards.iter().enumerate() {
			if !ok {
				break;
			}
			let (cm, _) = self.pick_rule(v, lo, hi, elig, prefix, num::id(k));
			if let Ok(c) = usize::try_from(c_i32)
				&& c < MAX_HAND
				&& ((cm >> c) & 1) != 0
			{
				order.push(c);
				prefix |= 1u32 << c;
			} else {
				ok = false;
			}
		}
		if ok {
			let (_, stop) = self.pick_rule(v, lo, hi, elig, prefix, num::id(cards.len()));
			ok &= stop;
		}
		if !ok {
			return self.finish_step(None);
		}
		self.finish_step(Some((a, Some((v, &order)))))
	}

	/// The position in the hand of the card `id`, which the hand holds.
	fn hand_position(&self, id: u32) -> usize {
		let hand = &self.g.areas.hand.cards;
		hand.iter()
			.position(|c| c.core.id == id)
			.expect("moving hand cards keeps every card in the hand")
	}

	/// Takes a move between two cards the environment has just found, which
	/// the game always allows.
	fn reorder(&mut self, act: Action) {
		assert!(
			self.exec_action(act),
			"the game refused {act:?} between two cards it holds"
		);
	}

	/// Moves the forced cards past the first [`MAX_HAND`] hand cards to the
	/// front of the hand. Every selection must hold the forced cards, and
	/// the observation and the pick rules only cover those first cards.
	fn show_forced_cards(&mut self) {
		if self.g.flow.phase != Phase::Round {
			return;
		}
		let unseen = |hand: &[PlayingCard]| {
			let mut past = hand.iter().skip(MAX_HAND);
			Some(MAX_HAND + past.position(|card| card.forced.is_locked())?)
		};
		while let Some(from) = unseen(&self.g.areas.hand.cards) {
			self.reorder(Action::MoveHand {
				from: num::byte(from),
				to: 0,
			});
		}
	}

	fn hs_order_play(&mut self, order: &[usize]) -> CardMask {
		let ids: Vec<u32> = order
			.iter()
			.map(|&i| self.g.areas.hand.cards[i].core.id)
			.collect();
		for j in 1..ids.len() {
			let (p, q) = (self.hand_position(ids[j]), self.hand_position(ids[j - 1]));
			if p < q {
				self.reorder(Action::MoveHand {
					from: num::byte(p),
					to: num::byte(q),
				});
			}
		}
		ids.iter().map(|&id| self.hand_position(id)).collect()
	}

	fn reorder_jokers(&mut self, order: &[usize]) -> bool {
		let nj = self.g.areas.jokers.len();
		let mut target = Vec::with_capacity(nj);
		let mut used = vec![false; nj];
		for &idx in order {
			target.push(self.g.areas.jokers[idx].core.id);
			used[idx] = true;
		}
		for (i, &u) in used.iter().enumerate() {
			if !u {
				target.push(self.g.areas.jokers[i].core.id);
			}
		}
		let mut moved = false;
		for (k, &tid) in target.iter().enumerate() {
			if self.g.areas.jokers[k].core.id == tid {
				continue;
			}
			let offset = self.g.areas.jokers[k + 1..]
				.iter()
				.position(|c| c.core.id == tid)
				.expect("a joker that is not in place yet is further right");
			self.reorder(Action::MoveJoker {
				from: num::byte(k + 1 + offset),
				to: num::byte(k),
			});
			moved = true;
		}
		moved
	}

	fn apply_death_reorder(&mut self, order: &[usize]) -> CardMask {
		if order.len() == 2 && order[0] < order[1] {
			let (src, dst) = (order[0], order[1]);
			for k in (src..dst).rev() {
				self.reorder(Action::MoveHand {
					from: num::byte(k),
					to: num::byte(k + 1),
				});
			}
			let mut mask = CardMask::EMPTY;
			mask.insert(src);
			mask.insert(src + 1);
			mask
		} else {
			mask_of_slice(order)
		}
	}

	fn record_play_info(&self, mask: CardMask, ht: usize, info: &mut BalStepInfo) {
		let x = sel_ctx(&self.g);
		let bits = mask.bits();
		let n_played = mask.len();
		info.played_cards = num::id(n_played);
		let scoring = sel_eval(&x, bits, n_played);
		info.played_scoring = scoring.count_ones().cast_signed();
		for (i, pc) in self.g.areas.hand.cards.iter().take(x.nh).enumerate() {
			if pc.seal == Some(Seal::Blue) {
				info.blue_held += 1;
				info.blue_played += i32::from(mask.contains(i));
			}
		}
		info.hs_declared = num::id(ht);
	}

	/// Counts a step and takes it: `legal` is the action, with the verb and
	/// the cards of a selection, or `None` for a step that is not allowed.
	fn finish_step(&mut self, legal: Option<(usize, Option<Selection<'_>>)>) -> BalStepInfo {
		let mut info = BalStepInfo {
			hand_played: -1,
			hs_declared: -1,
			..BalStepInfo::default()
		};
		let earned0 = self.earned;
		let softlocks0 = self.softlocks;
		self.steps += 1;
		self.cached_mask = None;
		info.reward -= self.cfg.step_cost;
		match legal {
			None => info.illegal = 1,
			Some((a, None))
				if self.cfg.joker_filters
					&& (ACT_JOKER_FRONT..ACT_JOKER_FRONT + MAX_JOKERS).contains(&a) =>
			{
				let j = a - ACT_JOKER_FRONT;
				self.active_joker_filters |= 1u32 << j;
				self.filter_steps_this_hand = self.filter_steps_this_hand.saturating_add(1);
				self.refresh_core();
				info.reward = 0.0;
				self.finalize_step_info(earned0, softlocks0, &mut info);
				return info;
			}
			Some((ACT_REORDER_JOKERS, Some((_, order)))) => {
				self.jokers_reordered = true;
				self.active_joker_filters = 0;
				self.filter_steps_this_hand = 0;
				self.cached_mask = None;
				let may_matter = order_may_matter(&self.g);
				let moved = self.reorder_jokers(order);
				info.reorder_unneeded = u8::from(!may_matter || !moved);
				info.reward -= self.cfg.toggle_cost;
				self.auto_advance(&mut info);
			}
			Some((a, sel_order)) => {
				self.active_joker_filters = 0;
				self.filter_steps_this_hand = 0;
				self.cached_mask = None;
				self.refresh_core();
				self.step_valid_action(a, sel_order, &mut info);
			}
		}
		self.show_forced_cards();
		self.finalize_step_info(earned0, softlocks0, &mut info);
		info
	}

	#[inline]
	fn playing_cards_total(&self) -> usize {
		self.g.areas.deck.len()
			+ self.g.areas.hand.cards.len()
			+ self.g.areas.play.len()
			+ self.g.areas.discard.len()
	}

	#[inline]
	fn active_joker_mult_sum(&self, target: Joker) -> f64 {
		self.g
			.areas
			.jokers
			.iter()
			.filter(|j| !j.core.debuff && j.is_joker(target))
			.map(|j| j.ab.mult)
			.sum()
	}

	#[inline]
	fn active_joker_chips_sum(&self, target: Joker) -> f64 {
		self.g
			.areas
			.jokers
			.iter()
			.filter(|j| !j.core.debuff && j.is_joker(target))
			.map(|j| j.ab.chips)
			.sum()
	}

	#[inline]
	fn active_joker_xmult_sum(&self, target: Joker) -> f64 {
		self.g
			.areas
			.jokers
			.iter()
			.filter(|j| !j.core.debuff && j.is_joker(target))
			.map(|j| j.ab.x_mult)
			.sum()
	}

	fn step_valid_action(
		&mut self, a: usize, sel_order: Option<Selection<'_>>, info: &mut BalStepInfo,
	) {
		let prev_state = self.g.flow.state;
		let prev_chips = self.g.round.chips;
		let hands0 = self.g.run.hands_played;
		let round_hands0 = self.g.round.hands_played;
		let cards0 = self.playing_cards_total();
		let cons0 = self.g.areas.consumables.len();
		let spectrals0 = self
			.g
			.areas
			.consumables
			.iter()
			.filter(|c| matches!(c.kind, Kind::Spectral(_)))
			.count();
		let sort_id0 = self.g.areas.next_sort_id;
		let softlocks0 = self.softlocks;
		let rc_mult0 = self.active_joker_mult_sum(Joker::RedCard);
		let cerem_mult0 = self.active_joker_mult_sum(Joker::Ceremonial);
		let sq_chips0 = self.active_joker_chips_sum(Joker::Square);
		let run_chips0 = self.active_joker_chips_sum(Joker::Runner);
		let cas_chips0 = self.active_joker_chips_sum(Joker::Castle);
		let wee_chips0 = self.active_joker_chips_sum(Joker::Wee);
		let htr_xmult0 = self.active_joker_xmult_sum(Joker::HitTheRoad);
		let blind_disabled0 = self.g.blind.disabled;
		let was_active_boss = prev_state == State::SelectingHand
			&& self.g.blind.is_boss()
			&& !blind_disabled0;
		let mut todo_targets: u16 = 0;
		for j in &self.g.areas.jokers {
			if !j.core.debuff
				&& j.is_joker(Joker::TodoList)
				&& let Some(ht) = j.ab.to_do
			{
				todo_targets |= 1u16 << (ht as u8);
			}
		}
		let mut is_hand_play = false;

		let sim_act = if let Some((v, order)) = sel_order {
			if let Some(ht) = hand_verb_target(v) {
				is_hand_play = true;
				let mask = self.hs_order_play(order);
				if self.g.flow.state == State::SelectingHand {
					self.record_play_info(mask, ht, info);
				}
				Some(Action::Play(mask))
			} else if v == SEL_VERB_DISCARD {
				Some(Action::Discard(mask_of_slice(order)))
			} else if v < SEL_VERB_PICK {
				let slot = v - SEL_VERB_USE_CONS;
				let is_death = self
					.g
					.areas
					.consumables
					.get(slot)
					.is_some_and(|c| c.kind == Kind::Tarot(Tarot::Death));
				let mask = if is_death {
					self.apply_death_reorder(order)
				} else {
					mask_of_slice(order)
				};
				Some(Action::UseConsumable {
					index: num::byte(slot),
					targets: mask,
				})
			} else {
				let slot = v - SEL_VERB_PICK;
				let is_death = self
					.g
					.areas
					.pack_cards
					.get(slot)
					.and_then(AnyCard::as_card)
					.is_some_and(|c| c.kind == Kind::Tarot(Tarot::Death));
				let mask = if is_death {
					self.apply_death_reorder(order)
				} else {
					mask_of_slice(order)
				};
				Some(Action::PickPackCard {
					index: num::byte(slot),
					targets: mask,
				})
			}
		} else {
			decode_non_select_action(a)
		};

		let has_dna_active = self
			.g
			.areas
			.jokers
			.iter()
			.any(|j| !j.core.debuff && j.is_joker(Joker::Dna));
		let mut dna_cand = false;
		let mut dna_glass_or_sixth = false;
		let mut trading_cand = false;
		let mut sixth_cand = false;
		let mut faceless_cand = false;
		let bp_util_cand = {
			let jokers = &self.g.areas.jokers;
			let cons_room = num::float(cons0) < self.g.areas.limits.consumables.limit;
			let has_cons = cons0 > 0;
			let target_active = |t: Joker| jokers.iter().any(|jj| !jj.core.debuff && jj.is_joker(t));
			match sim_act {
				Some(Action::SelectBlind) => jokers.iter().enumerate().any(|(i, j)| {
					!j.core.debuff
						&& matches!(j.joker(), Some(Joker::Blueprint | Joker::Brainstorm))
						&& match shop_preview::resolve_copy_target(jokers, i) {
							Some(Joker::Burglar) => target_active(Joker::Burglar),
							Some(Joker::Cartomancer) => cons_room && target_active(Joker::Cartomancer),
							Some(Joker::Certificate) => target_active(Joker::Certificate),
							Some(Joker::Marble) => target_active(Joker::Marble),
							_ => false,
						}
				}),
				Some(Action::EndShop) => jokers.iter().enumerate().any(|(i, j)| {
					!j.core.debuff
						&& matches!(j.joker(), Some(Joker::Blueprint | Joker::Brainstorm))
						&& has_cons
						&& shop_preview::resolve_copy_target(jokers, i) == Some(Joker::Perkeo)
						&& target_active(Joker::Perkeo)
				}),
				_ => false,
			}
		};
		if prev_state == State::SelectingHand {
			match sim_act {
				Some(Action::Play(mask)) if mask.len() == 1 && round_hands0 < 0.5 => {
					if let Some(idx) = mask.lowest()
						&& let Some(pc) = self.g.areas.hand.cards.get(idx)
					{
						let hidden = self.cfg.hide_face_down && pc.core.face_down;
						if !hidden && !pc.core.debuff {
							let has_wee = self
								.g
								.areas
								.jokers
								.iter()
								.any(|j| !j.core.debuff && j.is_joker(Joker::Wee));
							dna_cand = has_dna_active
								&& (pc.enhancement != Enhancement::Base
									|| pc.core.edition.is_some()
									|| pc.seal.is_some()
									|| pc.rank >= Rank::Queen
									|| (pc.rank == Rank::Two && has_wee));
							let has_sixth = self
								.g
								.areas
								.jokers
								.iter()
								.any(|j| !j.core.debuff && j.is_joker(Joker::SixthSense));
							let cons_room0 =
								num::float(cons0) < self.g.areas.limits.consumables.limit;
							sixth_cand =
								has_sixth && cons_room0 && !pc.is_stone() && pc.rank == Rank::Six;
							dna_glass_or_sixth = pc.enhancement == Enhancement::Glass || sixth_cand;
						}
					}
				}
				Some(Action::Discard(mask)) => {
					if mask.len() >= 3 {
						let has_faceless = self
							.g
							.areas
							.jokers
							.iter()
							.any(|j| !j.core.debuff && j.is_joker(Joker::Faceless));
						if has_faceless {
							let par = self.g.areas.pareidolia();
							let n_faces = mask
								.indices()
								.filter(|&idx| {
									self.g
										.areas
										.hand
										.cards
										.get(idx)
										.is_some_and(|pc| pc.is_face(par))
								})
								.count();
							faceless_cand = n_faces >= 3;
						}
					}
					if mask.len() == 1 && self.g.round.discards_used < 0.5 {
						let has_trading = self
							.g
							.areas
							.jokers
							.iter()
							.any(|j| !j.core.debuff && j.is_joker(Joker::Trading));
						if has_trading
							&& let Some(idx) = mask.lowest()
							&& let Some(pc) = self.g.areas.hand.cards.get(idx)
						{
							let hidden = self.cfg.hide_face_down && pc.core.face_down;
							trading_cand = !hidden
								&& pc.seal.is_none()
								&& pc.core.edition.is_none()
								&& !matches!(
									pc.enhancement,
									Enhancement::Glass | Enhancement::Steel | Enhancement::Gold
								);
						}
					}
				}
				_ => {}
			}
		}

		let executed = match sim_act {
			Some(act) => self.exec_action(act),
			None => false,
		};
		if executed {
			self.jokers_reordered = false;
			let cards_after = self.playing_cards_total();
			let spectrals_after = self
				.g
				.areas
				.consumables
				.iter()
				.filter(|c| matches!(c.kind, Kind::Spectral(_)))
				.count();
			let played_hand_inc = (self.g.run.hands_played - hands0).abs() > f64::EPSILON;
			if dna_cand
				&& played_hand_inc
				&& (cards_after > cards0
					|| (dna_glass_or_sixth && self.g.areas.next_sort_id > sort_id0))
			{
				info.mech_flags |= MECH_FLAG_DNA;
			}
			if matches!(sim_act, Some(Action::SkipPack))
				&& self.softlocks == softlocks0
				&& self.active_joker_mult_sum(Joker::RedCard) > rc_mult0 + 0.5
			{
				info.mech_flags |= MECH_FLAG_RED_CARD;
			}
			if trading_cand && cards_after < cards0 {
				info.mech_flags |= MECH_FLAG_TRADING;
			}
			if sixth_cand
				&& played_hand_inc
				&& spectrals_after > spectrals0
				&& (cards_after < cards0 || has_dna_active)
			{
				info.mech_flags |= MECH_FLAG_SIXTH_SENSE;
			}
			if self.active_joker_chips_sum(Joker::Square) > sq_chips0 + 0.5 {
				info.mech_flags |= MECH_FLAG_SQUARE;
			}
			if faceless_cand {
				info.mech_flags |= MECH_FLAG_FACELESS;
			}
			if self.active_joker_chips_sum(Joker::Runner) > run_chips0 + 0.5 {
				info.mech_flags |= MECH_FLAG_RUNNER;
			}
			if self.active_joker_xmult_sum(Joker::HitTheRoad) > htr_xmult0 + 0.25 {
				info.mech_flags |= MECH_FLAG_HIT_ROAD;
			}
			if self.active_joker_chips_sum(Joker::Castle) > cas_chips0 + 0.5 {
				info.mech_flags |= MECH_FLAG_CASTLE;
			}
			if self.active_joker_chips_sum(Joker::Wee) > wee_chips0 + 0.5 {
				info.mech_flags |= MECH_FLAG_WEE;
			}
			if was_active_boss
				&& self.g.blind.disabled
				&& matches!(sim_act, Some(Action::SellJoker(_)))
			{
				info.mech_flags |= MECH_FLAG_LUCHADOR;
			}
			if bp_util_cand {
				info.mech_flags |= MECH_FLAG_BP_UTIL;
			}
		} else {
			info.illegal = 1;
		}

		if (self.g.run.hands_played - hands0).abs() > f64::EPSILON {
			let hand = self.g.history.last_hand_played;
			info.hand_played = i32::from(hand.expect("the game names a played hand") as u8);
			if executed && todo_targets != 0 && ((todo_targets >> info.hand_played) & 1) != 0 {
				info.mech_flags |= MECH_FLAG_TODO_LIST;
			}
			info.hand_score = self.g.run.last_hand_score.floor();
			if self.cfg.reward_best_score {
				let sc = if info.hand_score.is_finite() {
					info.hand_score
				} else {
					1e308
				};
				if sc > self.best_score {
					info.reward +=
						num::feat(sc.max(1.0).log10() - self.best_score.max(1.0).log10());
					self.best_score = sc;
				}
			}
		}
		if self.g.flow.state == State::RoundEval && prev_state != State::RoundEval {
			self.blind_beaten(info);
		}
		if self.cfg.reward_chips != 0.0
			&& (a == ACT_PLAY || is_hand_play)
			&& self.g.blind.chips > 0.0
		{
			info.reward += self.cfg.reward_chips
				* num::feat((self.g.round.chips - prev_chips) / self.g.blind.chips.max(1.0));
		}
		self.auto_advance(info);
		if executed
			&& matches!(sim_act, Some(Action::SelectBlind))
			&& self.active_joker_mult_sum(Joker::Ceremonial) > cerem_mult0 + 0.5
		{
			info.mech_flags |= MECH_FLAG_CEREMONIAL;
		}
	}

	fn finalize_step_info(&mut self, earned0: f64, softlocks0: i32, info: &mut BalStepInfo) {
		let win_reward = |env: &Self, chips: f64| -> f32 {
			if env.cfg.reward_best_score {
				return 0.0;
			}
			if env.cfg.reward_win_log {
				num::feat(chips.max(1.0).log10())
			} else {
				env.cfg.reward_win
			}
		};
		let lose_partial = |env: &Self| -> f32 {
			if env.cfg.reward_best_score {
				return 0.0;
			}
			let f = num::feat((env.g.round.chips / env.g.blind.chips).clamp(0.0, 1.0));
			if env.cfg.reward_money {
				f * num::feat(env.g.blind.dollars) / env.cfg.money_per_reward
			} else {
				f
			}
		};

		if self.cfg.endless_ante > 8
			&& !self.endless
			&& self.g.run_won()
			&& self.g.flow.state == State::RoundEval
		{
			self.endless = true;
			self.win_score = self.g.round.chips;
			info.reward += win_reward(self, self.g.round.chips);
			self.record(Step::Endless);
			self.auto_advance(info);
		}

		if self.endless && (self.is_env_terminal() || self.g.run.ante > self.cfg.endless_ante) {
			info.terminated = 1;
			info.won = 1;
			let beat = self.g.flow.state != State::GameOver && !self.is_env_terminal();
			info.score = if beat {
				self.g.round.chips
			} else {
				self.win_score
			};
			if beat {
				info.reward += win_reward(self, self.g.round.chips);
			} else if self.cfg.reward_lose_partial && self.g.blind.chips > 0.0 {
				info.reward += lose_partial(self);
			}
		} else if self.is_env_terminal() {
			info.terminated = 1;
			let won = self.g.run_won() && self.g.flow.state != State::GameOver;
			info.won = u8::from(won);
			info.score = self.g.round.chips;
			if won {
				info.reward += win_reward(self, self.g.round.chips);
			} else {
				info.reward += self.cfg.reward_lose;
				if self.cfg.reward_lose_partial && self.g.blind.chips > 0.0 {
					info.reward += lose_partial(self);
				}
			}
		} else if self.dead_end() {
			info.terminated = 1;
			info.dead_end = 1;
			info.score = self.g.round.chips;
			info.reward += self.cfg.reward_lose;
		} else if self.steps >= self.cfg.max_steps {
			info.truncated = 1;
		}

		info.earned = num::feat(self.earned - earned0);
		info.softlocks_avoided = self.softlocks - softlocks0;
		let blue = self.count_blue_seals();
		if self.cfg.reward_blue_seal != 0.0 {
			info.reward += self.cfg.reward_blue_seal * num::feat(f64::from(blue - self.blue_seals));
		}
		self.blue_seals = blue;
		info.blue_seals = blue;
		if self.cfg.reward_money {
			info.reward += info.earned / self.cfg.money_per_reward;
		}
		self.deckfix_round_start(info);
		info.ante = self.g.run.ante;
		info.round = self.g.run.round;
		#[expect(
			clippy::cast_possible_truncation,
			reason = "the game's money is a whole number of dollars; a balance beyond an i32 saturates"
		)]
		let dollars = self.g.run.dollars as i32;
		info.dollars = dollars;
		info.steps = self.steps;
	}

	/// Runs the Phase E1.5 zero-peeking combat solver for the current environment
	/// state given the neural policy's `policy_action` and optional econ weights.
	#[must_use]
	pub fn solve_combat(
		&self, policy_action: i32, weights: Option<CombatEconWeights>,
	) -> Option<CombatDecision> {
		if self.active_joker_filters != 0 {
			return None;
		}
		let mut m = [0u8; N_ACTIONS];
		self.mask(&mut m);
		solve_combat_step(
			&self.g,
			self.cfg.hide_face_down,
			self.jokers_reordered,
			&m,
			policy_action,
			weights,
		)
	}

	/// Runs Phase E1.5 combat solver given `(policy_action, policy_picks)` and
	/// `full_combat` (`false` = surgical policy-guarded mode, `true` = full oracle),
	/// with optional `fast_guard` skipping Ante `<= 2` CRN-24 discard simulation.
	#[must_use]
	pub fn solve_combat_with_picks_mode(
		&self, policy_action: i32, policy_picks: Option<[i32; MAX_PICKS]>, full_combat: bool,
		weights: Option<CombatEconWeights>, fast_guard: bool,
	) -> Option<CombatDecision> {
		if self.active_joker_filters != 0 {
			return None;
		}
		let mut m = [0u8; N_ACTIONS];
		self.mask(&mut m);
		crate::solver::solve_combat_step_with_mode(
			&self.g,
			self.cfg.hide_face_down,
			self.jokers_reordered,
			&m,
			policy_action,
			policy_picks,
			full_combat,
			weights,
			fast_guard,
		)
	}

	/// Runs Phase E1.5 combat solver given `(policy_action, policy_picks)` and
	/// `full_combat` (`false` = surgical policy-guarded mode, `true` = full oracle).
	#[must_use]
	pub fn solve_combat_with_picks(
		&self, policy_action: i32, policy_picks: Option<[i32; MAX_PICKS]>, full_combat: bool,
		weights: Option<CombatEconWeights>,
	) -> Option<CombatDecision> {
		self.solve_combat_with_picks_mode(policy_action, policy_picks, full_combat, weights, false)
	}

	/// Convenience wrapper overriding game heuristic weights from a 6- or 8-element slice.
	#[must_use]
	pub fn solve_combat_with_slice(
		&self, policy_action: i32, policy_picks: Option<[i32; MAX_PICKS]>, full_combat: bool,
		weights_row: Option<&[f64]>,
	) -> Option<CombatDecision> {
		self.solve_combat_with_slice_mode(policy_action, policy_picks, full_combat, weights_row, false)
	}

	/// Convenience wrapper with `fast_guard` mode toggle for high-throughput vectorized rollouts.
	#[must_use]
	pub fn solve_combat_with_slice_mode(
		&self, policy_action: i32, policy_picks: Option<[i32; MAX_PICKS]>, full_combat: bool,
		weights_row: Option<&[f64]>, fast_guard: bool,
	) -> Option<CombatDecision> {
		let w = weights_row.map(|s| CombatEconWeights::from_game_with_slice(&self.g, s));
		self.solve_combat_with_picks_mode(policy_action, policy_picks, full_combat, w, fast_guard)
	}
}

#[cfg(test)]
mod mech_flag_and_solver_tests {
	use super::*;
	use crate::card::{Kind, make_card};
	use crate::data::{Booster, Suit};

	fn mk_env_selecting(jokers: &[Joker]) -> BalEnv {
		let mut cfg = BalConfig::default();
		cfg.joker_filters = true;
		let mut env = BalEnv::new(cfg);
		env.reset("42");
		env.step_select(num::id(ACT_SELECT_BLIND), &[]);
		env.g.areas.jokers.clear();
		for &jk in jokers {
			let mut c = make_card(&mut env.g, Kind::Joker(jk));
			c.core.sell_cost = 2.0;
			crate::card::add_to_deck(&mut env.g, &mut c);
			env.g.areas.jokers.push(c);
		}
		env.refresh_core();
		env
	}

	#[test]
	fn test_mech_flags_dna_quality_vs_junk() {
		// Quality card (King) -> MECH_FLAG_DNA set
		let mut env_q = mk_env_selecting(&[Joker::Dna]);
		env_q.g.areas.hand.cards[0].rank = Rank::King;
		env_q.g.areas.hand.cards[0].enhancement = Enhancement::Base;
		env_q.g.areas.hand.cards[0].seal = None;
		env_q.g.areas.hand.cards[0].core.edition = None;
		env_q.g.areas.hand.cards[0].core.debuff = false;
		env_q.g.areas.hand.cards[0].core.face_down = false;
		let info_q = env_q.step_select(num::id(ACT_PLAY), &[0]);
		assert_eq!(info_q.illegal, 0);
		assert_ne!(info_q.mech_flags & MECH_FLAG_DNA, 0, "DNA quality King must set MECH_FLAG_DNA");

		// Junk card (plain 3) -> MECH_FLAG_DNA NOT set
		let mut env_j = mk_env_selecting(&[Joker::Dna]);
		env_j.g.areas.hand.cards[0].rank = Rank::Three;
		env_j.g.areas.hand.cards[0].enhancement = Enhancement::Base;
		env_j.g.areas.hand.cards[0].seal = None;
		env_j.g.areas.hand.cards[0].core.edition = None;
		env_j.g.areas.hand.cards[0].core.debuff = false;
		env_j.g.areas.hand.cards[0].core.face_down = false;
		let info_j = env_j.step_select(num::id(ACT_PLAY), &[0]);
		assert_eq!(info_j.illegal, 0);
		assert_eq!(info_j.mech_flags & MECH_FLAG_DNA, 0, "DNA plain 3 must NOT set MECH_FLAG_DNA");
	}

	#[test]
	fn test_mech_flags_trading_non_precious_vs_blue_seal() {
		// Non-precious plain 4 -> MECH_FLAG_TRADING set
		let mut env_ok = mk_env_selecting(&[Joker::Trading]);
		env_ok.g.areas.hand.cards[0].rank = Rank::Four;
		env_ok.g.areas.hand.cards[0].enhancement = Enhancement::Base;
		env_ok.g.areas.hand.cards[0].seal = None;
		env_ok.g.areas.hand.cards[0].core.edition = None;
		env_ok.g.areas.hand.cards[0].core.face_down = false;
		let info_ok = env_ok.step_select(num::id(ACT_DISCARD), &[0]);
		assert_eq!(info_ok.illegal, 0);
		assert_ne!(info_ok.mech_flags & MECH_FLAG_TRADING, 0, "Trading plain 4 must set MECH_FLAG_TRADING");

		// Precious Blue Seal card -> MECH_FLAG_TRADING NOT set
		let mut env_bs = mk_env_selecting(&[Joker::Trading]);
		env_bs.g.areas.hand.cards[0].rank = Rank::Four;
		env_bs.g.areas.hand.cards[0].enhancement = Enhancement::Base;
		env_bs.g.areas.hand.cards[0].seal = Some(Seal::Blue);
		env_bs.g.areas.hand.cards[0].core.edition = None;
		env_bs.g.areas.hand.cards[0].core.face_down = false;
		let info_bs = env_bs.step_select(num::id(ACT_DISCARD), &[0]);
		assert_eq!(info_bs.illegal, 0);
		assert_eq!(info_bs.mech_flags & MECH_FLAG_TRADING, 0, "Trading Blue Seal must NOT set MECH_FLAG_TRADING");
	}

	#[test]
	fn test_mech_flags_sixth_sense_and_ceremonial_and_red_card() {
		// Sixth Sense on non-stone 6 with consumable room -> MECH_FLAG_SIXTH_SENSE set
		let mut env_s = mk_env_selecting(&[Joker::SixthSense]);
		env_s.g.areas.consumables.clear();
		env_s.g.areas.hand.cards[0].rank = Rank::Six;
		env_s.g.areas.hand.cards[0].suit = Suit::Spades;
		env_s.g.areas.hand.cards[0].enhancement = Enhancement::Base;
		env_s.g.areas.hand.cards[0].core.debuff = false;
		env_s.g.areas.hand.cards[0].core.face_down = false;
		let info_s = env_s.step_select(num::id(ACT_PLAY), &[0]);
		assert_eq!(info_s.illegal, 0);
		assert_ne!(info_s.mech_flags & MECH_FLAG_SIXTH_SENSE, 0, "Sixth Sense on 6 with room must set flag");

		// Ceremonial Dagger slicing right-hand joker on SelectBlind -> MECH_FLAG_CEREMONIAL set
		let mut env_c = BalEnv::new(BalConfig::default());
		env_c.reset("7");
		env_c.g.areas.jokers.clear();
		let mut dag = make_card(&mut env_c.g, Kind::Joker(Joker::Ceremonial));
		let mut vic = make_card(&mut env_c.g, Kind::Joker(Joker::Joker));
		vic.core.sell_cost = 2.0;
		crate::card::add_to_deck(&mut env_c.g, &mut dag);
		crate::card::add_to_deck(&mut env_c.g, &mut vic);
		env_c.g.areas.jokers.push(dag);
		env_c.g.areas.jokers.push(vic);
		let info_c = env_c.step_select(num::id(ACT_SELECT_BLIND), &[]);
		assert_eq!(info_c.illegal, 0);
		assert_ne!(info_c.mech_flags & MECH_FLAG_CEREMONIAL, 0, "Ceremonial slice on SelectBlind must set flag");

		// Red Card skipping an open booster pack -> MECH_FLAG_RED_CARD set
		let mut env_r = BalEnv::new(BalConfig::default());
		env_r.reset("9");
		env_r.g.areas.jokers.clear();
		let mut rc = make_card(&mut env_r.g, Kind::Joker(Joker::RedCard));
		crate::card::add_to_deck(&mut env_r.g, &mut rc);
		env_r.g.areas.jokers.push(rc);
		env_r.g.flow.phase = Phase::Shop;
		env_r.g.flow.state = State::Shop;
		env_r.g.areas.shop_boosters.clear();
		let mut pk = make_card(&mut env_r.g, Kind::Booster(Booster::BuffoonNormal1));
		pk.core.cost = 0.0;
		env_r.g.areas.shop_boosters.push(pk);
		env_r.cached_mask = None;
		let open_info = env_r.step_select(num::id(ACT_OPEN), &[]);
		assert_eq!(open_info.illegal, 0);
		let skip_info = env_r.step_select(num::id(ACT_SKIP_PACK), &[]);
		assert_eq!(skip_info.illegal, 0);
		assert_ne!(skip_info.mech_flags & MECH_FLAG_RED_CARD, 0, "Red Card SkipPack must set flag");
	}

	#[test]
	fn test_solve_combat_returns_none_when_joker_filter_active() {
		let mut env = mk_env_selecting(&[Joker::Square]);
		let info_f = env.step_select(num::id(ACT_JOKER_FRONT + 0), &[]);
		assert_eq!(info_f.illegal, 0);
		assert_ne!(env.active_joker_filters, 0);
		assert!(
			env.solve_combat(num::id(ACT_PLAY), None).is_none(),
			"solve_combat must defer (return None) when active_joker_filters != 0"
		);
		assert!(
			env.solve_combat_with_picks_mode(num::id(ACT_PLAY), None, false, None, true)
				.is_none(),
			"solve_combat_with_picks_mode must defer when active_joker_filters != 0"
		);
	}

	#[test]
	fn test_mech_flags_extended_outlier_bits() {
		// Square (4-card play) + Wee (scoring 2) + TodoList (HighCard/Pair)
		let mut env = mk_env_selecting(&[Joker::Square, Joker::Wee, Joker::TodoList]);
		env.g.areas.jokers[2].ab.to_do = Some(crate::data::HandType::Pair);
		env.g.areas.hand.cards.truncate(5);
		for (i, r) in [Rank::Two, Rank::Two, Rank::Five, Rank::Seven, Rank::Nine].into_iter().enumerate() {
			let c = &mut env.g.areas.hand.cards[i];
			c.rank = r;
			c.suit = Suit::ALL[i % 4];
			c.enhancement = Enhancement::Base;
			c.core.debuff = false;
			c.core.face_down = false;
		}
		env.g.blind.chips = 1_000_000.0;
		let inf_p = env.step_select(num::id(ACT_PLAY), &[0, 1, 2, 3]);
		assert_eq!(inf_p.illegal, 0);
		assert_ne!(inf_p.mech_flags & MECH_FLAG_SQUARE, 0, "Square 4-card play must set bit");
		assert_ne!(inf_p.mech_flags & MECH_FLAG_WEE, 0, "Wee scoring 2s must set bit");
		assert_ne!(inf_p.mech_flags & MECH_FLAG_TODO_LIST, 0, "TodoList Pair must set bit");

		// Runner (Straight play)
		let mut env_r = mk_env_selecting(&[Joker::Runner]);
		env_r.g.areas.hand.cards.truncate(5);
		for (i, r) in [Rank::Five, Rank::Six, Rank::Seven, Rank::Eight, Rank::Nine].into_iter().enumerate() {
			let c = &mut env_r.g.areas.hand.cards[i];
			c.rank = r;
			c.suit = Suit::ALL[i % 4];
			c.enhancement = Enhancement::Base;
			c.core.debuff = false;
			c.core.face_down = false;
		}
		env_r.g.blind.chips = 1_000_000.0;
		let inf_r = env_r.step_select(num::id(ACT_PLAY), &[0, 1, 2, 3, 4]);
		assert_eq!(inf_r.illegal, 0);
		assert_ne!(inf_r.mech_flags & MECH_FLAG_RUNNER, 0, "Runner Straight must set bit");

		// Faceless (3 faces) + HitTheRoad (Jack) + Castle (Hearts)
		let mut env_d = mk_env_selecting(&[Joker::Faceless, Joker::HitTheRoad, Joker::Castle]);
		env_d.g.round.castle_suit = Suit::Hearts;
		env_d.g.round.discards_left = 2.0;
		env_d.g.areas.hand.cards.truncate(4);
		for (i, (s, r)) in [(Suit::Hearts, Rank::Jack), (Suit::Spades, Rank::Queen), (Suit::Clubs, Rank::King), (Suit::Diamonds, Rank::Three)].into_iter().enumerate() {
			let c = &mut env_d.g.areas.hand.cards[i];
			c.suit = s;
			c.rank = r;
			c.enhancement = Enhancement::Base;
			c.core.debuff = false;
			c.core.face_down = false;
		}
		let inf_d = env_d.step_select(num::id(ACT_DISCARD), &[0, 1, 2]);
		assert_eq!(inf_d.illegal, 0);
		assert_ne!(inf_d.mech_flags & MECH_FLAG_FACELESS, 0, "Faceless 3-face discard must set bit");
		assert_ne!(inf_d.mech_flags & MECH_FLAG_HIT_ROAD, 0, "HitTheRoad Jack discard must set bit");
		assert_ne!(inf_d.mech_flags & MECH_FLAG_CASTLE, 0, "Castle Heart discard must set bit");

		// Luchador selling on active Boss Blind
		let mut env_l = BalEnv::new(BalConfig::default());
		env_l.reset("88");
		env_l.step_select(num::id(ACT_SKIP_BLIND), &[]);
		env_l.step_select(num::id(ACT_SKIP_BLIND), &[]);
		env_l.step_select(num::id(ACT_SELECT_BLIND), &[]);
		assert!(env_l.g.blind.is_boss() && !env_l.g.blind.disabled);
		env_l.g.areas.jokers.clear();
		let mut luch = make_card(&mut env_l.g, Kind::Joker(Joker::Luchador));
		crate::card::add_to_deck(&mut env_l.g, &mut luch);
		env_l.g.areas.jokers.push(luch);
		env_l.cached_mask = None;
		let inf_l = env_l.step_select(num::id(ACT_SELL_JOKER), &[]);
		assert_eq!(inf_l.illegal, 0);
		assert_ne!(inf_l.mech_flags & MECH_FLAG_LUCHADOR, 0, "Selling Luchador on active boss must set bit");

		// Blueprint copying Burglar on SelectBlind -> MECH_FLAG_BP_UTIL set
		let mut env_bp = BalEnv::new(BalConfig::default());
		env_bp.reset("77");
		env_bp.g.areas.jokers.clear();
		let mut bp = make_card(&mut env_bp.g, Kind::Joker(Joker::Blueprint));
		let mut bg = make_card(&mut env_bp.g, Kind::Joker(Joker::Burglar));
		crate::card::add_to_deck(&mut env_bp.g, &mut bp);
		crate::card::add_to_deck(&mut env_bp.g, &mut bg);
		env_bp.g.areas.jokers.push(bp);
		env_bp.g.areas.jokers.push(bg);
		env_bp.cached_mask = None;
		let inf_bp = env_bp.step_select(num::id(ACT_SELECT_BLIND), &[]);
		assert_eq!(inf_bp.illegal, 0);
		assert_ne!(inf_bp.mech_flags & MECH_FLAG_BP_UTIL, 0, "Blueprint copying Burglar on SelectBlind must set bit");
	}
}
