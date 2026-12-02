//! The joker reorder of the native environment (`sim::balatro`): the mask of
//! `BalConfig::reorder_mask` hides a reorder only where no order of the jokers
//! changes what the next action does, and every action but a reorder opens
//! the reorder again.

use std::sync::Arc;

use sim::balatro::{
	ACT_PLAY, ACT_REORDER_JOKERS, ACT_SELL_CONS, ACT_SELL_JOKER, ACT_SKIP_BLIND, ACT_USE_CONS,
	BalConfig, BalEnv, BalStepInfo, HS_CTX, MAX_PICKS, N_ACTIONS, N_SEL_VERBS, OBS_SIZE, SEL_F,
	StartPoint, sel_verb_index,
};
use sim::canon::{self, Canon};
use sim::data::{ALL_JOKERS, Back, Edition, Joker, Rarity};
use sim::inject::Inject;
use sim::rng::Xorshift;
use sim::{Action, CardMask, Game, SEED_CHARS, Stake, State, num, obs};

/// The seed of the walks' random choices.
const WALK_SEED: u64 = 0x2545_f491_4f6c_dd1d;

/// Jokers whose effects can depend on each other's place, which every
/// other walk draws from: random draws from all jokers rarely meet them.
const INTERACTING: [Joker; 26] = {
	use Joker as J;
	[
		J::MidasMask,
		J::Vampire,
		J::Dna,
		J::Matador,
		J::Bull,
		J::Bootstraps,
		J::Vagabond,
		J::J8Ball,
		J::Superposition,
		J::Seance,
		J::SixthSense,
		J::Baseball,
		J::Cavendish,
		J::Photograph,
		J::Smiley,
		J::Baron,
		J::ShootTheMoon,
		J::Madness,
		J::Burglar,
		J::Cartomancer,
		J::RiffRaff,
		J::Ceremonial,
		J::Chicot,
		J::Marble,
		J::Oops,
		J::GrosMichel,
	]
};

fn env_at(game: Game, reorder_mask: bool) -> BalEnv {
	let mut env = BalEnv::new(BalConfig {
		reorder_mask,
		..BalConfig::default()
	});
	let start = StartPoint {
		game,
		script: String::new(),
		id: 0,
	};
	env.set_start(Some(Arc::new(start)), false);
	env.reset("START");
	env
}

/// What the environment allows next: the action mask and the selection
/// specs.
struct Allowed {
	mask: [u8; N_ACTIONS],
	specs: [i32; N_SEL_VERBS * 3],
}

fn allowed(env: &mut BalEnv) -> Allowed {
	let mut obs = vec![0.0; OBS_SIZE];
	let (mut sel, mut hctx) = ([0.0; SEL_F], [0; HS_CTX]);
	let mut next = Allowed {
		mask: [0; N_ACTIONS],
		specs: [0; N_SEL_VERBS * 3],
	};
	env.write_all_obs(
		&mut obs,
		&mut sel,
		&mut next.mask,
		&mut next.specs,
		&mut hctx,
	);
	next
}

fn reorder_offered(game: &Game, reorder_mask: bool) -> bool {
	allowed(&mut env_at(game.clone(), reorder_mask)).mask[ACT_REORDER_JOKERS] != 0
}

fn with(mut game: Game, jokers: &[Joker]) -> Game {
	for &joker in jokers {
		game.inject(Inject::joker(joker));
	}
	game
}

/// A new run at its first blind select.
fn blind_select() -> Game {
	Game::new_run("REORDER", Back::Red, Stake::White)
}

fn selecting_hand() -> Game {
	let mut game = blind_select();
	game.step(Action::SelectBlind)
		.expect("the first blind can be played");
	game
}

/// Plays the blind on deck and beats it with one card, into the shop.
fn beat_blind(game: &mut Game) {
	game.step(Action::SelectBlind)
		.expect("the blind on deck can be played");
	game.round.chips = game.blind.chips;
	let mut first = CardMask::EMPTY;
	first.insert(0);
	game.step(Action::Play(first))
		.expect("a card can be played");
	game.step(Action::CashOut)
		.expect("a beaten blind cashes out");
	assert_eq!(game.flow.state, State::Shop);
}

/// The first shop, which leads to the Big Blind.
fn shop() -> Game {
	let mut game = blind_select();
	beat_blind(&mut game);
	game
}

/// The second shop, which leads to the boss blind, selected without a
/// decision.
fn shop_before_boss() -> Game {
	let mut game = shop();
	game.step(Action::EndShop).expect("the shop can be left");
	beat_blind(&mut game);
	game
}

/// An example state: `jokers` added to the game `start` makes.
struct Case {
	name: &'static str,
	start: fn() -> Game,
	jokers: &'static [Joker],
}

impl Case {
	fn game(&self) -> Game {
		with((self.start)(), self.jokers)
	}
}

const fn case(name: &'static str, start: fn() -> Game, jokers: &'static [Joker]) -> Case {
	Case {
		name,
		start,
		jokers,
	}
}

#[test]
fn the_mask_keeps_every_reorder_whose_order_can_matter() {
	use Joker as J;
	assert_eq!(J::Arrowhead.rarity(), Rarity::Uncommon);
	let cases = [
		case("Madness and Burglar", blind_select, &[
			J::Madness,
			J::Burglar,
		]),
		case("Madness and Cartomancer", blind_select, &[
			J::Madness,
			J::Cartomancer,
		]),
		case("Chicot and Burglar before a boss", shop_before_boss, &[
			J::Chicot,
			J::Burglar,
		]),
		case("Ceremonial Dagger", blind_select, &[
			J::Joker,
			J::Ceremonial,
		]),
		case("Ceremonial Dagger before a boss", shop_before_boss, &[
			J::Ceremonial,
			J::Joker,
		]),
		case("a joker a new Brainstorm can copy", blind_select, &[
			J::Joker,
			J::Burglar,
		]),
		case("DNA and Midas Mask", selecting_hand, &[
			J::Dna,
			J::MidasMask,
		]),
		case("Midas Mask and Vampire", selecting_hand, &[
			J::MidasMask,
			J::Vampire,
		]),
		case("Matador and Bull", selecting_hand, &[J::Matador, J::Bull]),
		case("Matador and Vagabond", selecting_hand, &[
			J::Matador,
			J::Vagabond,
		]),
		case("two xMult jokers", selecting_hand, &[
			J::Cavendish,
			J::CardSharp,
		]),
		case("+Mult and xMult jokers", selecting_hand, &[
			J::Joker,
			J::Cavendish,
		]),
		case("+Mult and xMult on played cards", selecting_hand, &[
			J::Smiley,
			J::Photograph,
		]),
		case("+Mult and xMult on held cards", selecting_hand, &[
			J::ShootTheMoon,
			J::Baron,
		]),
		case("Baseball Card with an Uncommon", selecting_hand, &[
			J::Baseball,
			J::Arrowhead,
			J::Jolly,
		]),
		case("two consumable creators", selecting_hand, &[
			J::Superposition,
			J::Seance,
		]),
		case("Oops! All 6s and Gros Michel", selecting_hand, &[
			J::Oops,
			J::GrosMichel,
		]),
		case("a copy joker", shop, &[J::Blueprint, J::Joker]),
		case("two of one joker", shop, &[J::Joker, J::Joker]),
		case("six jokers", shop, &[
			J::Sly,
			J::Wily,
			J::Clever,
			J::Devious,
			J::Crafty,
			J::Banner,
		]),
	];
	for c in &cases {
		assert!(
			reorder_offered(&c.game(), true),
			"{}: the reorder stays",
			c.name
		);
	}
	let mut polychrome = selecting_hand();
	polychrome.inject(Inject::Joker {
		joker: J::Joker,
		edition: Some(Edition::Polychrome),
		eternal: false,
	});
	assert!(
		reorder_offered(&with(polychrome, &[J::Jolly]), true),
		"a Polychrome joker and +Mult"
	);
}

#[test]
fn the_mask_hides_reorders_whose_order_cannot_matter() {
	use Joker as J;
	let cases = [
		case("shop", shop, &[J::Joker, J::Jolly, J::Cavendish]),
		case("one acting joker in the shop", shop_before_boss, &[
			J::Joker,
			J::Burglar,
		]),
		case("Madness alone at a blind", blind_select, &[
			J::Joker,
			J::Madness,
		]),
		case("only +Mult", selecting_hand, &[J::Joker, J::Jolly, J::Sly]),
		case("one xMult", selecting_hand, &[
			J::Cavendish,
			J::Sly,
			J::Smiley,
		]),
	];
	for c in &cases {
		let game = c.game();
		assert!(
			reorder_offered(&game, false),
			"{}: legal without the mask",
			c.name
		);
		assert!(!reorder_offered(&game, true), "{}: masked", c.name);
	}
}

#[test]
fn a_reorder_the_mask_would_hide_is_reported() {
	use Joker as J;
	let order = [1, 0];
	let unneeded = |game: Game| {
		let info = env_at(game, false).step_select(num::id(ACT_REORDER_JOKERS), &order);
		assert_eq!(info.illegal, 0);
		info.reorder_unneeded
	};
	assert_eq!(unneeded(with(shop(), &[J::Joker, J::Jolly])), 1);
	assert_eq!(unneeded(with(shop(), &[J::Ceremonial, J::Joker])), 0);
}

#[test]
fn every_action_but_a_reorder_opens_the_reorder_again() {
	use Joker as J;
	let cases = [
		(with(blind_select(), &[J::Joker, J::Jolly]), ACT_SKIP_BLIND),
		(
			with(selecting_hand(), &[J::Joker, J::Jolly, J::Sly]),
			ACT_SELL_JOKER + 2,
		),
	];
	for (game, action) in cases {
		let order: Vec<i32> = (0..game.areas.jokers.len()).rev().map(num::id).collect();
		let mut env = env_at(game, false);
		let state = env.game().flow.state;
		assert_eq!(
			env.step_select(num::id(ACT_REORDER_JOKERS), &order).illegal,
			0
		);
		assert_eq!(allowed(&mut env).mask[ACT_REORDER_JOKERS], 0, "{state:?}");
		assert_eq!(
			env.step_select(num::id(action), &[]).illegal,
			0,
			"{state:?}"
		);
		assert_eq!(env.game().flow.state, state);
		assert_eq!(allowed(&mut env).mask[ACT_REORDER_JOKERS], 1, "{state:?}");
	}
}

/// Cards for the selection verb `verb`, chosen at random among those the
/// environment allows next, until it allows stopping.
fn picks(env: &BalEnv, verb: usize, specs: &[i32], rng: &mut Xorshift) -> Vec<i32> {
	let (lo, hi) = (specs[verb * 3], specs[verb * 3 + 1]);
	let eligible = specs[verb * 3 + 2].cast_unsigned();
	let mut picked = Vec::new();
	if hi < 0 {
		return picked;
	}
	let mut chosen = 0u32;
	if sel_verb_index(ACT_REORDER_JOKERS) != Some(verb) {
		for (i, card) in env.game().areas.hand.cards.iter().enumerate() {
			chosen |= u32::from(card.forced.is_locked()) << i;
		}
	}
	loop {
		let (cards, stop) = env.pick_rule(verb, lo, hi, eligible, chosen, num::id(picked.len()));
		if cards == 0 || (stop && rng.chance(0.5)) {
			return picked;
		}
		let choices: Vec<i32> = (0..32).filter(|i| cards >> i & 1 != 0).collect();
		let card = choices[rng.below(choices.len())];
		chosen |= 1 << card;
		picked.push(card);
	}
}

/// What a step leaves: the game with its jokers in id order, and what the
/// step reports.
#[derive(PartialEq)]
struct Outcome {
	game: Canon,
	info: String,
}

fn outcome(env: &BalEnv, info: &BalStepInfo) -> Outcome {
	let mut game = env.game().clone();
	game.areas.jokers.sort_by_key(|c| c.core.id);
	Outcome {
		game: canon::from_sim(&mut game),
		info: format!("{info:?}"),
	}
}

/// The next step of `game` after reordering its jokers to `order` (joker
/// positions), taking `action` with `cards`; a joker sale sells the same
/// joker wherever the reorder put it.
fn after(game: &Game, order: &[usize], action: usize, cards: &[i32]) -> Outcome {
	let mut env = env_at(game.clone(), false);
	let picks: Vec<i32> = order.iter().map(|&i| num::id(i)).collect();
	let reorder = env.step_select(num::id(ACT_REORDER_JOKERS), &picks);
	assert_eq!(reorder.illegal, 0, "the reorder {order:?} is legal");
	let action = if (ACT_SELL_JOKER..ACT_SELL_CONS).contains(&action) {
		let id = game.areas.jokers[action - ACT_SELL_JOKER].core.id;
		let jokers = &env.game().areas.jokers;
		ACT_SELL_JOKER
			+ jokers
				.iter()
				.position(|c| c.core.id == id)
				.expect("a reorder keeps every joker")
	} else {
		action
	};
	let info = env.step_select(num::id(action), cards);
	outcome(&env, &info)
}

fn shuffled(n: usize, rng: &mut Xorshift) -> Vec<usize> {
	let mut order: Vec<usize> = (0..n).collect();
	for i in (1..n).rev() {
		order.swap(i, rng.below(i + 1));
	}
	order
}

/// Checks that every tried order of the jokers of `game`, where the order
/// cannot matter, gives the same next step for one random action.
fn check_orders(game: &Game, next: &Allowed, rng: &mut Xorshift) {
	let n = game.areas.jokers.len();
	assert!(n <= MAX_PICKS, "one reorder picks every joker");
	let legal: Vec<usize> = (0..N_ACTIONS)
		.filter(|&a| next.mask[a] != 0 && a != ACT_REORDER_JOKERS)
		.collect();
	let action = legal[rng.below(legal.len())];
	let base = env_at(game.clone(), false);
	let cards = sel_verb_index(action).map_or_else(Vec::new, |v| picks(&base, v, &next.specs, rng));
	let identity: Vec<usize> = (0..n).collect();
	let want = after(game, &identity, action, &cards);
	for _ in 0..6 {
		let order = shuffled(n, rng);
		let got = after(game, &order, action, &cards);
		if got != want {
			let keys: Vec<&String> = want
				.game
				.iter()
				.filter(|&(k, v)| got.game.get(k) != Some(v))
				.map(|(k, _)| k)
				.take(8)
				.collect();
			let jokers: Vec<_> = game
				.areas
				.jokers
				.iter()
				.map(|c| (c.kind, c.core.edition))
				.collect();
			panic!(
				"{:?} with {jokers:?}: the order {order:?} changes action {action} {cards:?} \
				 (step info equal: {}; differing keys: {keys:?})",
				game.flow.state,
				got.info == want.info,
			);
		}
	}
}

/// The masked states checked, by state.
#[derive(Debug, Default)]
struct Checked {
	hand: usize,
	shop: usize,
	blind: usize,
	pack: usize,
}

#[test]
fn a_masked_reorder_changes_nothing_the_next_action_does() {
	const GAMES: u64 = 96;
	const TURNS: usize = 300;
	let mut checked = Checked::default();
	for g in 0..GAMES {
		let rng = &mut Xorshift::new(WALK_SEED ^ (g << 1));
		let seed: String = (0..8)
			.map(|_| char::from(SEED_CHARS[rng.below(SEED_CHARS.len())]))
			.collect();
		let stake = if g % 4 < 2 { Stake::White } else { Stake::Gold };
		let mut game = Game::new_run(&seed, Back::Red, stake);
		game.inject(Inject::Dollars(40.0));
		for _ in 0..2 + rng.below(3) {
			let edition = [
				None,
				None,
				None,
				Some(Edition::Holo),
				Some(Edition::Polychrome),
			];
			game.inject(Inject::Joker {
				joker: if g % 2 == 0 {
					ALL_JOKERS[rng.below(ALL_JOKERS.len())]
				} else {
					INTERACTING[rng.below(INTERACTING.len())]
				},
				edition: edition[rng.below(edition.len())],
				eternal: false,
			});
		}
		let mut env = env_at(game, false);
		for _ in 0..TURNS {
			let next = allowed(&mut env);
			if next.mask[ACT_REORDER_JOKERS] != 0 && !env.reorder_may_matter() {
				check_orders(env.game(), &next, rng);
				*match env.game().flow.state {
					State::SelectingHand => &mut checked.hand,
					State::Shop => &mut checked.shop,
					State::BlindSelect => &mut checked.blind,
					_ => &mut checked.pack,
				} += 1;
			}
			let keep = rng.chance(0.8);
			let gives_up =
				|a: usize| a == ACT_SKIP_BLIND || (ACT_SELL_JOKER..ACT_USE_CONS).contains(&a);
			let legal: Vec<usize> = (0..N_ACTIONS)
				.filter(|&a| next.mask[a] != 0 && !(keep && gives_up(a)))
				.collect();
			let best = (next.mask[ACT_PLAY] != 0 && rng.chance(0.85))
				.then(|| obs::top_plays(env.game(), 1))
				.and_then(|plays| plays.first().copied());
			let (action, cards) = if let Some(best) = best {
				let hand = &env.game().areas.hand.cards;
				let cards = best
					.mask
					.indices()
					.filter(|&i| !hand[i].forced.is_locked())
					.map(num::id)
					.collect();
				(ACT_PLAY, cards)
			} else {
				let action = legal[rng.below(legal.len())];
				let cards = sel_verb_index(action)
					.map_or_else(Vec::new, |v| picks(&env, v, &next.specs, rng));
				(action, cards)
			};
			let info = env.step_select(num::id(action), &cards);
			if info.terminated != 0 || info.truncated != 0 {
				break;
			}
		}
	}
	let Checked {
		hand,
		shop,
		blind,
		pack,
	} = checked;
	assert!(
		hand >= 300 && shop >= 1_000 && blind >= 250 && pack >= 250,
		"masked states checked: {checked:?}"
	);
}
