//! Python bindings for `sim::balatro`: `StartPool`, `BalatroCoreEnv`,
//! `BalatroCoreVecEnv` and the functions that describe their layout.

use std::sync::Arc;

use numpy::ndarray::Dimension;
use numpy::{
	Element, PyArray1, PyArray2, PyArrayDyn, PyArrayMethods, PyReadonlyArray, PyReadonlyArray1,
	PyReadonlyArray2, PyReadwriteArrayDyn, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use rayon::prelude::*;
use sim::balatro::{
	self, BalConfig, BalEnv, BalStepInfo, COMBAT_ARM_F, HS_CTX, MAX_COMBAT_ARMS, MAX_PICKS,
	N_ACTIONS, N_SEL_VERBS, OBS_GROUPS, OBS_SIZE, SEL_F, StartPoint, load_starts,
};
use sim::data::{Back, HandType};
use sim::game::{Game, State};
use sim::solver::{COMBAT_WEIGHT_COLS, COMBAT_WEIGHT_FULL_COLS, OverrideKind};
use sim::{Card, MAX_SEED_LEN, Stake, num};

use crate::game::parse_back;
use crate::rows::{borrow, slice};

fn parse_deck(deck: &str, stake: u8) -> PyResult<(Back, Stake)> {
	let back = parse_back(deck)?;
	let stake = Stake::try_from(stake).map_err(|e| PyValueError::new_err(e.to_string()))?;
	Ok((back, stake))
}

#[expect(
	clippy::too_many_arguments,
	clippy::fn_params_excessive_bools,
	reason = "mirrors Python keyword options for BalatroEnv / BalatroVecEnv"
)]
fn make_config(
	deck: &str, stake: u8, max_steps: i32, reward_blind: f32, reward_win: f32,
	reward_win_log: bool, endless_ante: i32, reward_lose: f32, reward_lose_partial: bool,
	reward_money: bool, money_per_reward: f32, reward_chips: f32, reward_blue_seal: f32,
	reward_skip_deferred: bool, step_cost: f32, toggle_cost: f32, reorder_mask: bool,
	disable_softlocks: bool, obs_hide_face_down: bool, record: bool, auto_cashout: bool,
	joker_filters: bool,
) -> PyResult<BalConfig> {
	let (back, stake) = parse_deck(deck, stake)?;
	if max_steps <= 0 {
		return Err(PyValueError::new_err(format!(
			"max_steps must be positive, got {max_steps}"
		)));
	}
	if reward_money && !(money_per_reward.is_finite() && money_per_reward > 0.0) {
		return Err(PyValueError::new_err(format!(
			"reward_money needs a positive, finite money_per_reward, got {money_per_reward}"
		)));
	}
	Ok(BalConfig {
		back,
		stake,
		max_steps,
		reward_blind,
		reward_win,
		reward_win_log,
		endless_ante,
		reward_lose,
		reward_lose_partial,
		reward_money,
		money_per_reward,
		reward_best_score: false,
		reward_deckfix: 0.0,
		reward_chips,
		reward_blue_seal,
		reward_skip_deferred,
		step_cost,
		toggle_cost,
		reorder_mask,
		disable_softlocks,
		hide_face_down: obs_hide_face_down,
		record,
		auto_cashout,
		joker_filters,
	})
}

/// The values of the input array `a`, named `name` in errors.
///
/// # Errors
///
/// Returns a `ValueError` if `a` does not have the shape `shape` or is not
/// contiguous.
fn input<'a, T: Element, D: Dimension>(
	a: &'a PyReadonlyArray<'_, T, D>, name: &str, shape: &[usize],
) -> PyResult<&'a [T]> {
	if a.shape() != shape {
		return Err(PyValueError::new_err(format!(
			"{name} has shape {:?}, expected {shape:?}",
			a.shape()
		)));
	}
	a.as_slice()
		.map_err(|e| PyValueError::new_err(format!("{name} is not contiguous: {e}")))
}

/// The five arrays an environment writes into (see
/// `BalEnv::write_all_obs`), borrowed for writing.
struct Outputs<'py> {
	obs: PyReadwriteArrayDyn<'py, f32>,
	sel: PyReadwriteArrayDyn<'py, f32>,
	mask: PyReadwriteArrayDyn<'py, u8>,
	specs: PyReadwriteArrayDyn<'py, i32>,
	hctx: PyReadwriteArrayDyn<'py, i32>,
}

impl<'py> Outputs<'py> {
	/// Borrows the arrays. Each must have the shape `lead` followed by its
	/// own: `lead` is empty for one environment and `[n]` for `n` of them.
	///
	/// # Errors
	///
	/// Returns a `ValueError` if an array has another shape or is in use.
	fn borrow(
		py: Python<'py>, lead: &[usize], obs: &Bound<'py, PyArrayDyn<f32>>,
		sel: &Bound<'py, PyArrayDyn<f32>>, mask: &Bound<'py, PyArrayDyn<u8>>,
		specs: &Bound<'py, PyArrayDyn<i32>>, hctx: &Bound<'py, PyArrayDyn<i32>>,
	) -> PyResult<Outputs<'py>> {
		let shape = |own: &[usize]| [lead, own].concat();
		Ok(Outputs {
			obs: borrow(obs.as_unbound(), py, &shape(&[OBS_SIZE]))?,
			sel: borrow(sel.as_unbound(), py, &shape(&[SEL_F]))?,
			mask: borrow(mask.as_unbound(), py, &shape(&[N_ACTIONS]))?,
			specs: borrow(specs.as_unbound(), py, &shape(&[N_SEL_VERBS, 3]))?,
			hctx: borrow(hctx.as_unbound(), py, &shape(&[HS_CTX]))?,
		})
	}

	/// # Errors
	///
	/// Returns a `ValueError` if an array is not contiguous.
	fn buffers(&mut self) -> PyResult<Buffers<'_>> {
		Ok(Buffers {
			obs: slice(&mut self.obs)?,
			sel: slice(&mut self.sel)?,
			mask: slice(&mut self.mask)?,
			specs: slice(&mut self.specs)?,
			hctx: slice(&mut self.hctx)?,
		})
	}
}

/// The values of the output arrays: all of them, or one environment's.
struct Buffers<'a> {
	obs: &'a mut [f32],
	sel: &'a mut [f32],
	mask: &'a mut [u8],
	specs: &'a mut [i32],
	hctx: &'a mut [i32],
}

impl<'a> Buffers<'a> {
	/// The buffers of each environment, for arrays whose shapes were checked
	/// to hold a row per environment.
	fn rows(self) -> impl IndexedParallelIterator<Item = Buffers<'a>> {
		self.obs
			.par_chunks_mut(OBS_SIZE)
			.zip(self.sel.par_chunks_mut(SEL_F))
			.zip(self.mask.par_chunks_mut(N_ACTIONS))
			.zip(self.specs.par_chunks_mut(N_SEL_VERBS * 3))
			.zip(self.hctx.par_chunks_mut(HS_CTX))
			.map(|((((obs, sel), mask), specs), hctx)| Buffers {
				obs,
				sel,
				mask,
				specs,
				hctx,
			})
	}

	fn write(self, env: &mut BalEnv) {
		env.write_all_obs(self.obs, self.sel, self.mask, self.specs, self.hctx);
	}
}

fn step_info_to_dict<'py>(py: Python<'py>, s: &BalStepInfo) -> PyResult<Bound<'py, PyDict>> {
	let d = PyDict::new(py);
	d.set_item("reward", s.reward)?;
	d.set_item("terminated", s.terminated != 0)?;
	d.set_item("truncated", s.truncated != 0)?;
	d.set_item("won", s.won != 0)?;
	d.set_item("illegal", s.illegal != 0)?;
	d.set_item("ante", s.ante)?;
	d.set_item("round", s.round)?;
	d.set_item("dollars", s.dollars)?;
	d.set_item("steps", s.steps)?;
	d.set_item("score", s.score)?;
	d.set_item("earned", s.earned)?;
	d.set_item("blinds", s.blinds)?;
	d.set_item("softlocks_avoided", s.softlocks_avoided)?;
	d.set_item("dead_end", s.dead_end != 0)?;
	d.set_item("reorder_unneeded", s.reorder_unneeded != 0)?;
	d.set_item("hand_played", s.hand_played)?;
	d.set_item("blue_seals", s.blue_seals)?;
	d.set_item("played_cards", s.played_cards)?;
	d.set_item("played_scoring", s.played_scoring)?;
	d.set_item("blue_held", s.blue_held)?;
	d.set_item("blue_played", s.blue_played)?;
	d.set_item("hs_declared", s.hs_declared)?;
	d.set_item("hand_score", s.hand_score)?;
	d.set_item("deck_drop", s.deck_drop)?;
	d.set_item("round_start", s.round_start != 0)?;
	d.set_item("deck_metrics", s.deck_metrics.to_vec())?;
	d.set_item("mech_flags", s.mech_flags)?;
	Ok(d)
}

/// A game's playing cards and round counters, for deck-fixing metrics:
///
/// - `cards`, uint8 `(n, 3)`: (rank id 2..14, suit 0..3 in Spades, Hearts,
///   Clubs, Diamonds order, enhancement id with 6 = Stone) of every card the
///   run owns. The first `n_deck` rows are the draw pile, the next `n_hand`
///   the hand in order, then the played and the discarded cards.
/// - `hand_size`, `hands_left`, `discards_left`, `hands_played`,
///   `discards_used`, `selecting_hand`, `ante`, `round`.
/// - `consumables` and `jokers` (their kinds), `n_consumables`, `n_jokers`,
///   `dollars`.
fn deck_stats_dict<'py>(py: Python<'py>, g: &Game) -> PyResult<Bound<'py, PyDict>> {
	let a = &g.areas;
	let rows: Vec<u8> = a
		.deck
		.iter()
		.chain(&a.hand.cards)
		.chain(&a.play)
		.chain(&a.discard)
		.flat_map(|c| [c.rank as u8, c.suit as u8, c.enhancement as u8])
		.collect();
	let n = rows.len() / 3;
	let kinds = |cs: &[Card]| {
		cs.iter()
			.map(|c| format!("{:?}", c.kind))
			.collect::<Vec<_>>()
	};
	let d = PyDict::new(py);
	d.set_item("cards", PyArray1::from_vec(py, rows).reshape([n, 3])?)?;
	d.set_item("n_deck", a.deck.len())?;
	d.set_item("n_hand", a.hand.cards.len())?;
	d.set_item("hand_size", a.hand.limit.limit)?;
	d.set_item("hands_left", g.round.hands_left)?;
	d.set_item("discards_left", g.round.discards_left)?;
	d.set_item("hands_played", g.round.hands_played)?;
	d.set_item("discards_used", g.round.discards_used)?;
	d.set_item("selecting_hand", g.flow.state == State::SelectingHand)?;
	d.set_item("ante", g.run.ante)?;
	d.set_item("round", g.run.round)?;
	d.set_item("n_consumables", a.consumables.len())?;
	d.set_item("consumables", kinds(&a.consumables))?;
	d.set_item("dollars", g.run.dollars)?;
	d.set_item("n_jokers", a.jokers.len())?;
	d.set_item("jokers", kinds(&a.jokers))?;
	Ok(d)
}

/// Start points for `BalatroCoreEnv.set_start` and
/// `BalatroCoreVecEnv.set_start`: games replayed from `.bal` scripts up to a
/// chosen action. Its ids count from 0 in the order the points were added.
#[pyclass(name = "StartPool", module = "antezero_sim")]
#[derive(Default)]
pub struct PyStartPool {
	pub(crate) pts: Vec<Arc<StartPoint>>,
}

#[pymethods]
impl PyStartPool {
	#[new]
	fn new() -> PyStartPool {
		PyStartPool::default()
	}

	/// The number of start points.
	fn __len__(&self) -> usize {
		self.pts.len()
	}

	/// Replays the `.bal` script and adds the game after each action count
	/// of `ks` as a start point. Returns the ids of the new points, in the
	/// order of `ks`.
	///
	/// Raises `ValueError`, and adds no point, if the script does not give a
	/// start point for every count: its header or a line is not of the
	/// format, a line is not legal in the game, it has fewer lines than a
	/// count, or the run is over at a count. A count below 0 is refused too.
	#[expect(
		clippy::needless_pass_by_value,
		reason = "PyO3 extracts a Python list argument as a Vec by value"
	)]
	fn add(&mut self, py: Python<'_>, script: &str, ks: Vec<i32>) -> PyResult<Vec<i32>> {
		let steps: Vec<usize> = ks
			.iter()
			.map(|&k| usize::try_from(k))
			.collect::<Result<_, _>>()
			.map_err(|_| PyValueError::new_err("ks must not hold a negative action count"))?;
		let points = py
			.detach(|| load_starts(script, &steps))
			.map_err(|e| PyValueError::new_err(e.to_string()))?;
		let first = self.pts.len();
		self.pts
			.extend(points.into_iter().zip(first..).map(|(mut point, id)| {
				point.id = num::id(id);
				Arc::new(point)
			}));
		Ok((first..self.pts.len()).map(num::id).collect())
	}

	/// The script that leads to start point `id`: the header line and the
	/// action lines. Raises `ValueError` for an id the pool does not hold.
	fn script(&self, id: i32) -> PyResult<&str> {
		Ok(&point_of(self, id)?.script)
	}

	/// Point `id`'s deck and round counters (see `deck_stats_dict`).
	/// Raises `ValueError` for an id the pool does not hold.
	fn deck_stats<'py>(&self, py: Python<'py>, id: i32) -> PyResult<Bound<'py, PyDict>> {
		let p = usize::try_from(id)
			.ok()
			.and_then(|i| self.pts.get(i))
			.ok_or_else(|| PyValueError::new_err(format!("no start point {id}")))?;
		deck_stats_dict(py, &p.game)
	}

	/// The point's state as the real game would dump it (JSON, the shape of the mod's `az_state`; "" for a bad id).
	fn state_json(&self, id: i32) -> String {
		usize::try_from(id)
			.ok()
			.and_then(|i| self.pts.get(i))
			.map_or(String::new(), |p| p.game.clone().to_dump().to_string())
	}

	/// Loads a `state_json` dump (`Game::from_dump`) directly as a start point and returns its id.
	fn add_state_json(&mut self, py: Python<'_>, state_json: &str) -> PyResult<i32> {
		let g = py.detach(|| -> Result<Game, String> {
			let val: serde_json::Value =
				serde_json::from_str(state_json).map_err(|e| format!("invalid state JSON: {e}"))?;
			let g = Game::from_dump(&val).map_err(|e| e.to_string())?;
			if g.is_terminal() {
				return Err("state dump is already terminal".to_string());
			}
			Ok(g)
		}).map_err(PyValueError::new_err)?;
		let id = num::id(self.pts.len());
		self.pts.push(Arc::new(StartPoint {
			game: g,
			script: String::new(),
			id,
		}));
		Ok(id)
	}
}

/// Point `id` of `pool`.
///
/// # Errors
///
/// Returns a `ValueError` for an id the pool does not hold.
fn point_of(pool: &PyStartPool, id: i32) -> PyResult<&Arc<StartPoint>> {
	usize::try_from(id)
		.ok()
		.and_then(|i| pool.pts.get(i))
		.ok_or_else(|| {
			PyValueError::new_err(format!(
				"start id {id} is not in the pool, which holds {} points",
				pool.pts.len()
			))
		})
}

/// What `set_start(pool, id, ...)` asks for: no start point (a new run) for
/// no pool or the id `-1`, and the pool's point `id` otherwise.
///
/// # Errors
///
/// Returns a `ValueError` for any other id the pool does not hold.
fn start_point(pool: Option<&PyStartPool>, id: i32) -> PyResult<Option<Arc<StartPoint>>> {
	let Some(pool) = pool.filter(|_| id != -1) else {
		return Ok(None);
	};
	point_of(pool, id).map(|point| Some(Arc::clone(point)))
}

/// The seed of a new game: the seed itself, or the index it is derived from.
#[derive(Clone, Copy)]
enum Seed<'a> {
	Text(&'a str),
	Index(u64),
}

/// One game of Balatro with `RLBalatro`'s lean actions and observation.
///
/// The 152 actions: 0 play, 1 discard, 2 select the blind, 3 skip it, 4
/// reroll the boss, 5 cash out (the env does that itself), 6 leave the shop,
/// 7 reroll it, 8..15 buy shop card `i`, 16..23 buy and use it, 24..27 redeem
/// voucher `i`, 28..31 open booster `i`, 32..39 take pack card `i`, 40 skip
/// the pack, 41..60 sell joker `i`, 61..70 sell consumable `i`, 71..80 use
/// consumable `i`, 140 reorder the jokers, and 141..151 play a declared
/// poker hand (`balatro_hands()` order, without High Card). Actions 81..139
/// are never legal: they are joker moves of `RLBalatro` that its lean
/// actions do not use, kept for the numbering.
///
/// 32 of the actions are selection verbs, which take cards: play, discard,
/// the ten uses, the eight pack picks, the reorder and the eleven declared
/// hands, numbered 0 to 31 in this order. `reset_into` and `step_into` write
/// five arrays, which must be C-contiguous and have these shapes and dtypes:
///
/// - `obs`, float32 `(8282,)`: the observation (`balatro_obs_layout`);
/// - `sel`, float32 `(44,)`: all 0 but entry 7, the chips the blind still
///   needs;
/// - `mask`, uint8 `(152,)`: 1 for each legal action (all 0 once the game is
///   over);
/// - `specs`, int32 `(32, 3)`: for each selection verb the fewest and the
///   most cards to pick (the most is `-1` if the verb is not legal or takes
///   no cards) and the bit set of the cards that can be picked first;
/// - `hctx`, int32 `(32,)`: the hand a policy computes the pick masks of
///   declared hands from.
///
/// Options: `deck` (a deck key such as `"b_red"`) and `stake` (1 to 8) of
/// new runs; `max_steps`, the steps after which an episode is truncated;
/// `reward_blind` for each blind beaten; `reward_win` for a won run, or with
/// `reward_win_log` the log10 of the chips of its last round; `endless_ante`
/// above 8 to play on after the win until that ante's boss is beaten;
/// `reward_lose` for a lost run, plus with `reward_lose_partial` the share of
/// the blind's chips that was scored; `reward_money` to pay the dollars
/// earned over `money_per_reward` in place of `reward_blind`; `reward_chips`
/// times the share of the blind's chips a played hand scores;
/// `reward_blue_seal` for each Blue Seal the deck gains;
/// `reward_skip_deferred` to pay a skipped blind when the next one is
/// beaten; `step_cost` taken from every step and `toggle_cost` from a joker
/// reorder; `disable_softlocks` to allow skipping a pack the game would be
/// stuck in; `obs_hide_face_down` to show nothing of face-down cards;
/// `record` to keep the game's script.
///
/// Raises `ValueError` for an unknown deck or stake, a `max_steps` below 1,
/// or `reward_money` with a `money_per_reward` that is not positive and
/// finite.
#[pyclass(name = "BalatroCoreEnv", module = "antezero_sim")]
pub struct PyBalatroEnv {
	env: BalEnv,
}

#[pymethods]
impl PyBalatroEnv {
	#[new]
	#[pyo3(signature = (
		deck = "b_red",
		stake = 1,
		max_steps = 5000,
		reward_blind = 1.0,
		reward_win = 10.0,
		reward_win_log = false,
		endless_ante = 0,
		reward_lose = 0.0,
		reward_lose_partial = true,
		reward_money = false,
		money_per_reward = 15.0,
		reward_chips = 0.0,
		reward_blue_seal = 0.0,
		reward_skip_deferred = false,
		step_cost = 0.0,
		toggle_cost = 0.0,
		reorder_mask = false,
		disable_softlocks = false,
		obs_hide_face_down = false,
		record = false,
		auto_cashout = false,
		joker_filters = false,
	))]
	#[expect(
		clippy::too_many_arguments,
		clippy::fn_params_excessive_bools,
		reason = "Python keyword constructor mirrors RLBalatro's BalatroEnv options"
	)]
	fn new(
		deck: &str, stake: u8, max_steps: i32, reward_blind: f32, reward_win: f32,
		reward_win_log: bool, endless_ante: i32, reward_lose: f32, reward_lose_partial: bool,
		reward_money: bool, money_per_reward: f32, reward_chips: f32, reward_blue_seal: f32,
		reward_skip_deferred: bool, step_cost: f32, toggle_cost: f32, reorder_mask: bool,
		disable_softlocks: bool, obs_hide_face_down: bool, record: bool, auto_cashout: bool,
		joker_filters: bool,
	) -> PyResult<PyBalatroEnv> {
		let cfg = make_config(
			deck,
			stake,
			max_steps,
			reward_blind,
			reward_win,
			reward_win_log,
			endless_ante,
			reward_lose,
			reward_lose_partial,
			reward_money,
			money_per_reward,
			reward_chips,
			reward_blue_seal,
			reward_skip_deferred,
			step_cost,
			toggle_cost,
			reorder_mask,
			disable_softlocks,
			obs_hide_face_down,
			record,
			auto_cashout,
			joker_filters,
		)?;
		Ok(PyBalatroEnv {
			env: BalEnv::new(cfg),
		})
	}

	/// Starts a game and writes the five arrays: the start point set with
	/// `set_start`, or a new run. Exactly one of `seed_index` and `seed_str`
	/// is given, the other is `None`: the seed, or the index a seed is
	/// derived from. Raises `ValueError`, and starts nothing, for both or
	/// neither, for a seed that a script header cannot hold (empty, longer
	/// than 32 bytes, or with whitespace or `#`) or for an array of the wrong
	/// shape.
	#[expect(
		clippy::too_many_arguments,
		reason = "PyO3 method takes all 5 preallocated observation/mask arrays in one call"
	)]
	fn reset_into<'py>(
		&mut self, py: Python<'py>, seed_index: Option<u64>, seed_str: Option<&str>,
		obs: &Bound<'py, PyArrayDyn<f32>>, sel: &Bound<'py, PyArrayDyn<f32>>,
		mask: &Bound<'py, PyArrayDyn<u8>>, specs: &Bound<'py, PyArrayDyn<i32>>,
		hctx: &Bound<'py, PyArrayDyn<i32>>,
	) -> PyResult<()> {
		let seed = match (seed_index, seed_str) {
			(Some(index), None) => Seed::Index(index),
			(None, Some(seed)) => Seed::Text(seed),
			_ => {
				return Err(PyValueError::new_err(
					"exactly one of seed_index and seed_str must be given",
				));
			}
		};
		if let Seed::Text(seed) = seed
			&& (seed.is_empty()
				|| seed.len() > MAX_SEED_LEN
				|| seed.contains(|c: char| c.is_whitespace() || c == '#'))
		{
			return Err(PyValueError::new_err(format!(
				"a seed is 1 to {MAX_SEED_LEN} bytes without whitespace or '#'"
			)));
		}
		let mut out = Outputs::borrow(py, &[], obs, sel, mask, specs, hctx)?;
		let buffers = out.buffers()?;
		match seed {
			Seed::Text(seed) => self.env.reset(seed),
			Seed::Index(index) => self.env.reset_index(index),
		}
		buffers.write(&mut self.env);
		Ok(())
	}

	/// Takes `action` with the cards `picks` and writes the five arrays.
	///
	/// A selection verb takes `picks`: hand positions in pick order (joker
	/// positions for the joker reorder), without the cards the boss forces
	/// into the selection. Other actions ignore `picks`. An action the mask
	/// does not allow, or cards it cannot take, only count as a step.
	///
	/// Returns a dict: `reward` (float); `terminated`, `truncated`, `won`,
	/// `illegal`, `dead_end` (bool); `ante`, `round`, `dollars` (negative in
	/// debt), `steps`, `blinds` (beaten this step), `softlocks_avoided`,
	/// `blue_seals` (in the deck) (int); `score` (on the last step, the
	/// chips of the last round) and `earned` (dollars this step) (float);
	/// and for a step that played a hand `hand_played` (the hand's position
	/// in `balatro_hands()`, else `-1`), `hs_declared` (the hand declared,
	/// 12 for action 0, else `-1`), `hand_score`, `played_cards`,
	/// `played_scoring`, `blue_held` and `blue_played`.
	///
	/// After a step that ends the game, call `reset_into`. Raises
	/// `ValueError`, and takes no step, for an array of the wrong shape.
	#[expect(
		clippy::too_many_arguments,
		clippy::needless_pass_by_value,
		reason = "PyO3 extracts picks Vec and all 5 preallocated observation arrays by value"
	)]
	fn step_into<'py>(
		&mut self, py: Python<'py>, action: i32, picks: Vec<i32>,
		obs: &Bound<'py, PyArrayDyn<f32>>, sel: &Bound<'py, PyArrayDyn<f32>>,
		mask: &Bound<'py, PyArrayDyn<u8>>, specs: &Bound<'py, PyArrayDyn<i32>>,
		hctx: &Bound<'py, PyArrayDyn<i32>>,
	) -> PyResult<Bound<'py, PyDict>> {
		let mut out = Outputs::borrow(py, &[], obs, sel, mask, specs, hctx)?;
		let buffers = out.buffers()?;
		let info = self.env.step_select(action, &picks);
		buffers.write(&mut self.env);
		step_info_to_dict(py, &info)
	}

	/// Sets the deck and the stake of the new runs that later resets start.
	/// Raises `ValueError`, and changes neither, if one of them is unknown.
	fn set_deck(&mut self, deck: &str, stake: u8) -> PyResult<()> {
		let (back, stake) = parse_deck(deck, stake)?;
		self.env.set_deck(back, stake);
		Ok(())
	}

	/// `BalConfig::reward_best_score`. Raises `ValueError` when turning it
	/// on with `reward_money` set.
	fn set_reward_best_score(&mut self, on: bool) -> PyResult<()> {
		self.env
			.set_reward_best_score(on)
			.map_err(PyValueError::new_err)
	}

	/// Makes later resets start from point `id` of `pool`, which keeps its
	/// own deck and stake. A `pool` of `None` or an `id` of `-1` goes back
	/// to new runs. Raises `ValueError` for any other id the pool does not
	/// hold.
	///
	/// With `reseed`, a reset restarts the game's random streams from its
	/// seed. Cards already dealt are not dealt again: a point inside a round
	/// keeps its hand and the order of its draw pile, so the cards drawn
	/// until the round ends are the same under every seed. Without it the
	/// game replays the randomness of the recorded run.
	fn set_start(&mut self, pool: Option<&PyStartPool>, id: i32, reseed: bool) -> PyResult<()> {
		self.env.set_start(start_point(pool, id)?, reseed);
		Ok(())
	}

	/// The id of the start point the game started from, `-1` for a new run.
	fn episode_start(&self) -> i32 {
		self.env.episode_start()
	}

	/// The `.bal` script of the game so far (`StartPool.add` replays it), or
	/// `""` if the env does not `record`.
	fn script(&self) -> &str {
		self.env.script()
	}

	/// The game's deck and round counters (see `deck_stats_dict`).
	fn deck_stats<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
		deck_stats_dict(py, self.env.game())
	}

	/// `BalConfig::reward_deckfix`. Raises `ValueError` for a negative or
	/// non-finite reward.
	fn set_reward_deckfix(&mut self, per_bit: f32) -> PyResult<()> {
		self.env
			.set_reward_deckfix(per_bit)
			.map_err(PyValueError::new_err)
	}

	/// The deck's card entropy (bits) now, and its lowest at a round start
	/// this episode.
	fn deck_entropy(&self) -> (f64, f64) {
		self.env.deck_entropy()
	}

	/// Loads a `state_json` dump directly into this env and writes the 5 observation/mask arrays.
	#[expect(
		clippy::too_many_arguments,
		reason = "PyO3 method takes state JSON and all 5 preallocated observation arrays in one call"
	)]
	#[pyo3(signature = (state_json, obs, sel, mask, specs, hctx, auto_advance = false))]
	fn load_state_json<'py>(
		&mut self, py: Python<'py>, state_json: &str, obs: &Bound<'py, PyArrayDyn<f32>>,
		sel: &Bound<'py, PyArrayDyn<f32>>, mask: &Bound<'py, PyArrayDyn<u8>>,
		specs: &Bound<'py, PyArrayDyn<i32>>, hctx: &Bound<'py, PyArrayDyn<i32>>,
		auto_advance: bool,
	) -> PyResult<()> {
		let g = py
			.detach(|| -> Result<Game, String> {
				let val: serde_json::Value = serde_json::from_str(state_json)
					.map_err(|e| format!("invalid state JSON: {e}"))?;
				Game::from_dump(&val).map_err(|e| e.to_string())
			})
			.map_err(PyValueError::new_err)?;
		let mut out = Outputs::borrow(py, &[], obs, sel, mask, specs, hctx)?;
		let buffers = out.buffers()?;
		self.env.load_game(g, auto_advance);
		buffers.write(&mut self.env);
		Ok(())
	}

	/// Returns the current game state as a canonical dump JSON string.
	fn state_json(&self) -> String {
		self.env.game().clone().to_dump().to_string()
	}

	/// Clones this environment and optionally resamples hidden state (`resample_hidden`).
	#[pyo3(signature = (resample_seed = None))]
	fn clone_env(&self, resample_seed: Option<u64>) -> PyBalatroEnv {
		PyBalatroEnv {
			env: self.env.clone_resampled(resample_seed),
		}
	}

	/// Writes the current observation/mask arrays without stepping.
	fn write_obs<'py>(
		&mut self, py: Python<'py>, obs: &Bound<'py, PyArrayDyn<f32>>,
		sel: &Bound<'py, PyArrayDyn<f32>>, mask: &Bound<'py, PyArrayDyn<u8>>,
		specs: &Bound<'py, PyArrayDyn<i32>>, hctx: &Bound<'py, PyArrayDyn<i32>>,
	) -> PyResult<()> {
		let mut out = Outputs::borrow(py, &[], obs, sel, mask, specs, hctx)?;
		let buffers = out.buffers()?;
		buffers.write(&mut self.env);
		Ok(())
	}

	/// Returns `(state_name, ante, round, chips, blind_chips, run_won, is_terminal)`.
	fn status(&self) -> (&'static str, i32, i32, f64, f64, bool, bool) {
		self.env.status_tuple()
	}

	/// Evaluates Phase E1.5/E2 combat solver for a single env given `policy_action`
	/// and optional `(policy_picks, full_combat, weights)`.
	/// Returns `None` if no intervention applies, else `(action_id, picks, kind_id)`.
	#[pyo3(signature = (policy_action, policy_picks = None, full_combat = true, weights = None))]
	fn solve_combat(
		&self, policy_action: i32, policy_picks: Option<[i32; MAX_PICKS]>, full_combat: bool,
		weights: Option<Vec<f64>>,
	) -> PyResult<Option<(i32, [i32; MAX_PICKS], u8)>> {
		if let Some(ref w) = weights
			&& w.len() != COMBAT_WEIGHT_COLS
			&& w.len() != COMBAT_WEIGHT_FULL_COLS
		{
			return Err(PyValueError::new_err(format!(
				"weights has length {}, expected {COMBAT_WEIGHT_COLS} or {COMBAT_WEIGHT_FULL_COLS}",
				w.len()
			)));
		}
		let Some(dec) = self.env.solve_combat_with_slice(
			policy_action,
			policy_picks,
			full_combat,
			weights.as_deref(),
		) else {
			return Ok(None);
		};
		let kid = match dec.kind {
			OverrideKind::UtilitySwap => 0,
			OverrideKind::Play => 1,
			OverrideKind::Discard => 2,
			OverrideKind::CombatReorder => 3,
		};
		Ok(Some((dec.action, dec.picks, kid)))
	}
}

/// `num_envs` games stepped together on `threads` threads, each as a
/// `BalatroCoreEnv` with the same options. An env whose game ends starts
/// its next one in the same step.
///
/// The arrays of `reset_all` and `step_all` are the five of
/// `BalatroCoreEnv` with a leading axis of `num_envs`: `obs` float32
/// `(num_envs, 8282)`, `sel` float32 `(num_envs, 44)`, `masks` uint8
/// `(num_envs, 152)`, `specs` int32 `(num_envs, 32, 3)` and `hctx` int32
/// `(num_envs, 32)`, all C-contiguous.
///
/// Raises `ValueError` for what `BalatroCoreEnv` refuses and for a
/// `num_envs` or `threads` of 0.
fn shared_rayon_pool(threads: usize) -> PyResult<Arc<rayon::ThreadPool>> {
	use std::collections::HashMap;
	use std::sync::{Mutex, OnceLock};
	static POOLS: OnceLock<Mutex<HashMap<usize, Arc<rayon::ThreadPool>>>> = OnceLock::new();
	let map = POOLS.get_or_init(|| Mutex::new(HashMap::new()));
	let mut guard = map.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
	if let Some(p) = guard.get(&threads) {
		return Ok(p.clone());
	}
	let p = Arc::new(
		rayon::ThreadPoolBuilder::new()
			.num_threads(threads)
			.build()
			.map_err(|e| PyValueError::new_err(format!("cannot build thread pool: {e}")))?,
	);
	guard.insert(threads, p.clone());
	Ok(p)
}

#[pyclass(name = "BalatroCoreVecEnv", module = "antezero_sim")]
pub struct PyBalatroVecEnv {
	envs: Vec<BalEnv>,
	pool: Arc<rayon::ThreadPool>,
}

#[pymethods]
impl PyBalatroVecEnv {
	#[new]
	#[pyo3(signature = (
		num_envs,
		threads = 16,
		deck = "b_red",
		stake = 1,
		max_steps = 5000,
		reward_blind = 1.0,
		reward_win = 10.0,
		reward_win_log = false,
		endless_ante = 0,
		reward_lose = 0.0,
		reward_lose_partial = true,
		reward_money = false,
		money_per_reward = 15.0,
		reward_chips = 0.0,
		reward_blue_seal = 0.0,
		reward_skip_deferred = false,
		step_cost = 0.0,
		toggle_cost = 0.0,
		reorder_mask = false,
		disable_softlocks = false,
		obs_hide_face_down = false,
		record = false,
		auto_cashout = false,
		joker_filters = false,
	))]
	#[expect(
		clippy::too_many_arguments,
		clippy::fn_params_excessive_bools,
		reason = "Python keyword constructor mirrors RLBalatro's BalatroVecEnv options"
	)]
	fn new(
		num_envs: usize, threads: usize, deck: &str, stake: u8, max_steps: i32, reward_blind: f32,
		reward_win: f32, reward_win_log: bool, endless_ante: i32, reward_lose: f32,
		reward_lose_partial: bool, reward_money: bool, money_per_reward: f32, reward_chips: f32,
		reward_blue_seal: f32, reward_skip_deferred: bool, step_cost: f32, toggle_cost: f32,
		reorder_mask: bool, disable_softlocks: bool, obs_hide_face_down: bool, record: bool,
		auto_cashout: bool, joker_filters: bool,
	) -> PyResult<PyBalatroVecEnv> {
		if num_envs == 0 {
			return Err(PyValueError::new_err("num_envs must be > 0"));
		}
		let cfg = make_config(
			deck,
			stake,
			max_steps,
			reward_blind,
			reward_win,
			reward_win_log,
			endless_ante,
			reward_lose,
			reward_lose_partial,
			reward_money,
			money_per_reward,
			reward_chips,
			reward_blue_seal,
			reward_skip_deferred,
			step_cost,
			toggle_cost,
			reorder_mask,
			disable_softlocks,
			obs_hide_face_down,
			record,
			auto_cashout,
			joker_filters,
		)?;
		if threads == 0 {
			return Err(PyValueError::new_err("threads must be > 0"));
		}
		let pool = shared_rayon_pool(threads)?;
		let envs = pool.install(|| {
			(0..num_envs)
				.into_par_iter()
				.map(|_| BalEnv::new(cfg.clone()))
				.collect()
		});
		Ok(PyBalatroVecEnv { envs, pool })
	}

	/// Starts a game in every env and writes the five arrays. `seeds` is a
	/// uint64 array `(num_envs,)` of seed indices, one for each env's new
	/// run. Raises `ValueError`, and starts nothing, for an array of the
	/// wrong shape.
	#[expect(
		clippy::too_many_arguments,
		clippy::needless_pass_by_value,
		reason = "PyO3 extracts numpy array views by value"
	)]
	fn reset_all<'py>(
		&mut self, py: Python<'py>, seeds: PyReadonlyArray1<'py, u64>,
		obs: &Bound<'py, PyArrayDyn<f32>>, sel: &Bound<'py, PyArrayDyn<f32>>,
		masks: &Bound<'py, PyArrayDyn<u8>>, specs: &Bound<'py, PyArrayDyn<i32>>,
		hctx: &Bound<'py, PyArrayDyn<i32>>,
	) -> PyResult<()> {
		let n = self.envs.len();
		let seeds = input(&seeds, "seeds", &[n])?;
		let mut out = Outputs::borrow(py, &[n], obs, sel, masks, specs, hctx)?;
		let rows = out.buffers()?.rows();
		let (pool, envs) = (&self.pool, &mut self.envs);
		py.detach(|| {
			pool.install(|| {
				envs.par_iter_mut()
					.zip(seeds)
					.zip(rows)
					.for_each(|((env, &seed), row)| {
						env.reset_index(seed);
						row.write(env);
					});
			});
		});
		Ok(())
	}

	/// Takes one step in every env and writes the five arrays.
	///
	/// `actions` is an int32 array `(num_envs,)`. `picks` is an int32 array
	/// `(num_envs, 5)`: each env's cards as for `BalatroCoreEnv.step_into`,
	/// ended by a negative entry if there are fewer than 5. `reset_seeds` is
	/// a uint64 array `(num_envs,)`: the seed index of the game an env
	/// starts if this step ends its game; its arrays then show the new game.
	///
	/// Returns a dict with the keys of `BalatroCoreEnv.step_into`, each an
	/// array `(num_envs,)`: float32 `reward` and `earned`, float64 `score`
	/// and `hand_score`, bool `terminated` and `truncated`, uint8 `won` and
	/// `illegal`, and int32 for the others.
	///
	/// Raises `ValueError`, and steps no env, for an array of the wrong
	/// shape.
	#[expect(
		clippy::too_many_arguments,
		clippy::needless_pass_by_value,
		reason = "PyO3 extracts numpy array views by value"
	)]
	fn step_all<'py>(
		&mut self, py: Python<'py>, actions: PyReadonlyArray1<'py, i32>,
		picks: PyReadonlyArray2<'py, i32>, reset_seeds: PyReadonlyArray1<'py, u64>,
		obs: &Bound<'py, PyArrayDyn<f32>>, sel: &Bound<'py, PyArrayDyn<f32>>,
		masks: &Bound<'py, PyArrayDyn<u8>>, specs: &Bound<'py, PyArrayDyn<i32>>,
		hctx: &Bound<'py, PyArrayDyn<i32>>,
	) -> PyResult<Bound<'py, PyDict>> {
		let n = self.envs.len();
		let actions = input(&actions, "actions", &[n])?;
		let picks = input(&picks, "picks", &[n, MAX_PICKS])?;
		let reset_seeds = input(&reset_seeds, "reset_seeds", &[n])?;
		let mut out = Outputs::borrow(py, &[n], obs, sel, masks, specs, hctx)?;
		let rows = out.buffers()?.rows();
		let (pool, envs) = (&self.pool, &mut self.envs);
		let infos: Vec<BalStepInfo> = py.detach(|| {
			pool.install(|| {
				envs.par_iter_mut()
					.zip(actions)
					.zip(picks.par_chunks(MAX_PICKS))
					.zip(reset_seeds)
					.zip(rows)
					.map(|((((env, &action), picks), &seed), row)| {
						let k = picks.iter().take_while(|&&c| c >= 0).count();
						let info = env.step_select(action, &picks[..k]);
						if info.terminated != 0 || info.truncated != 0 {
							env.reset_index(seed);
						}
						row.write(env);
						info
					})
					.collect()
			})
		});
		infos_vec_to_dict(py, &infos)
	}

	/// Sets the deck and the stake of the new runs env `i` starts from its
	/// next reset on. Raises `ValueError`, and changes nothing, for an
	/// unknown deck or stake or an `i` that is not an env.
	fn set_deck(&mut self, i: usize, deck: &str, stake: u8) -> PyResult<()> {
		let (back, stake) = parse_deck(deck, stake)?;
		self.envs
			.get_mut(i)
			.ok_or_else(|| PyValueError::new_err("index out of range"))?
			.set_deck(back, stake);
		Ok(())
	}

	/// Enables or disables `BalConfig::auto_cashout` across every env slot.
	fn set_auto_cashout(&mut self, on: bool) {
		for env in &mut self.envs {
			env.set_auto_cashout(on);
		}
	}

	/// Writes combat Play/Discard candidate arms & features in parallel across
	/// requested slots (or all slots when `slot_indices` is `None`).
	#[expect(
		clippy::too_many_arguments,
		clippy::needless_pass_by_value,
		reason = "PyO3 extracts numpy array views by value and writes preallocated output arrays"
	)]
	#[pyo3(signature = (arm_masks, arm_is_discard, arm_actions, arm_picks, arm_feats, arm_valid, arm_counts, slot_indices = None))]
	fn write_combat_arms<'py>(
		&self, py: Python<'py>, arm_masks: &Bound<'py, PyArrayDyn<i32>>,
		arm_is_discard: &Bound<'py, PyArrayDyn<u8>>, arm_actions: &Bound<'py, PyArrayDyn<i32>>,
		arm_picks: &Bound<'py, PyArrayDyn<i32>>, arm_feats: &Bound<'py, PyArrayDyn<f32>>,
		arm_valid: &Bound<'py, PyArrayDyn<u8>>, arm_counts: &Bound<'py, PyArrayDyn<i32>>,
		slot_indices: Option<PyReadonlyArray1<'py, i32>>,
	) -> PyResult<()> {
		let n = self.envs.len();
		let slots: Vec<usize> = if let Some(si) = slot_indices {
			let s = si
				.as_slice()
				.map_err(|e| PyValueError::new_err(format!("slot_indices not contiguous: {e}")))?;
			let mut v = Vec::with_capacity(s.len());
			for &idx in s {
				if idx < 0 || (idx as usize) >= n {
					return Err(PyValueError::new_err(format!(
						"slot_indices entry {idx} out of range 0..{n}"
					)));
				}
				v.push(idx as usize);
			}
			v
		} else {
			(0..n).collect()
		};
		let k = slots.len();
		if k == 0 {
			return Ok(());
		}
		let mut m_rw = borrow(arm_masks.as_unbound(), py, &[k, MAX_COMBAT_ARMS])?;
		let mut d_rw = borrow(arm_is_discard.as_unbound(), py, &[k, MAX_COMBAT_ARMS])?;
		let mut a_rw = borrow(arm_actions.as_unbound(), py, &[k, MAX_COMBAT_ARMS])?;
		let mut p_rw = borrow(arm_picks.as_unbound(), py, &[k, MAX_COMBAT_ARMS, MAX_PICKS])?;
		let mut f_rw = borrow(arm_feats.as_unbound(), py, &[k, MAX_COMBAT_ARMS, COMBAT_ARM_F])?;
		let mut v_rw = borrow(arm_valid.as_unbound(), py, &[k, MAX_COMBAT_ARMS])?;
		let mut c_rw = borrow(arm_counts.as_unbound(), py, &[k])?;

		let m_out = slice(&mut m_rw)?;
		let d_out = slice(&mut d_rw)?;
		let a_out = slice(&mut a_rw)?;
		let p_out = slice(&mut p_rw)?;
		let f_out = slice(&mut f_rw)?;
		let v_out = slice(&mut v_rw)?;
		let c_out = slice(&mut c_rw)?;

		let (pool, envs) = (&self.pool, &self.envs);
		py.detach(|| {
			pool.install(|| {
				m_out
					.par_chunks_mut(MAX_COMBAT_ARMS)
					.zip(d_out.par_chunks_mut(MAX_COMBAT_ARMS))
					.zip(a_out.par_chunks_mut(MAX_COMBAT_ARMS))
					.zip(p_out.par_chunks_mut(MAX_COMBAT_ARMS * MAX_PICKS))
					.zip(f_out.par_chunks_mut(MAX_COMBAT_ARMS * COMBAT_ARM_F))
					.zip(v_out.par_chunks_mut(MAX_COMBAT_ARMS))
					.zip(c_out.par_iter_mut())
					.zip(slots.par_iter())
					.for_each(|(((((((mr, dr), ar), pr), fr), vr), cr), &sl)| {
						let cnt = envs[sl].write_combat_arms(mr, dr, ar, pr, fr, vr);
						*cr = i32::try_from(cnt).unwrap_or(0);
					});
			});
		});
		Ok(())
	}

	/// `BalConfig::reward_best_score` for every env. Raises `ValueError`
	/// when turning it on with `reward_money` set (every env shares it).
	fn set_reward_best_score(&mut self, on: bool) -> PyResult<()> {
		for env in &mut self.envs {
			env.set_reward_best_score(on)
				.map_err(PyValueError::new_err)?;
		}
		Ok(())
	}

	/// `BalConfig::reward_deckfix` for every env. Raises `ValueError` for a
	/// negative or non-finite reward.
	fn set_reward_deckfix(&mut self, per_bit: f32) -> PyResult<()> {
		for env in &mut self.envs {
			env.set_reward_deckfix(per_bit)
				.map_err(PyValueError::new_err)?;
		}
		Ok(())
	}

	/// `BalatroCoreEnv.set_start` for env `i`. Raises `ValueError` for an
	/// `i` that is not an env, too.
	fn set_start(
		&mut self, i: usize, pool: Option<&PyStartPool>, id: i32, reseed: bool,
	) -> PyResult<()> {
		let start = start_point(pool, id)?;
		self.envs
			.get_mut(i)
			.ok_or_else(|| PyValueError::new_err("index out of range"))?
			.set_start(start, reseed);
		Ok(())
	}

	/// The id of the start point the game of env `i` started from, `-1` for
	/// a new run. Raises `ValueError` for an `i` that is not an env.
	fn episode_start(&self, i: usize) -> PyResult<i32> {
		self.envs
			.get(i)
			.map(BalEnv::episode_start)
			.ok_or_else(|| PyValueError::new_err("index out of range"))
	}

	/// Overwrites the leading `len(envs)` slots from single-env snapshots,
	/// resampling hidden state in parallel on Rayon and writing the 5 obs arrays.
	#[expect(
		clippy::too_many_arguments,
		reason = "PyO3 method takes snapshots, seeds, and all 5 preallocated arrays"
	)]
	fn load_from_envs<'py>(
		&mut self, py: Python<'py>, srcs: Vec<PyRef<'py, PyBalatroEnv>>,
		resample_seeds: Vec<Option<u64>>, obs: &Bound<'py, PyArrayDyn<f32>>,
		sel: &Bound<'py, PyArrayDyn<f32>>, masks: &Bound<'py, PyArrayDyn<u8>>,
		specs: &Bound<'py, PyArrayDyn<i32>>, hctx: &Bound<'py, PyArrayDyn<i32>>,
	) -> PyResult<()> {
		let k = srcs.len();
		if k > self.envs.len() {
			return Err(PyValueError::new_err(format!(
				"cannot load {k} envs into VecEnv of capacity {}",
				self.envs.len()
			)));
		}
		if resample_seeds.len() != k {
			return Err(PyValueError::new_err(format!(
				"resample_seeds length {} != envs length {k}",
				resample_seeds.len()
			)));
		}
		let snap_refs: Vec<BalEnv> = srcs.iter().map(|s| s.env.clone()).collect();
		let mut out = Outputs::borrow(py, &[self.envs.len()], obs, sel, masks, specs, hctx)?;
		let rows = out.buffers()?.rows();
		let (pool, envs) = (&self.pool, &mut self.envs);
		py.detach(|| {
			pool.install(|| {
				envs.par_iter_mut()
					.zip(rows)
					.enumerate()
					.for_each(|(i, (env, row))| {
						if i < k {
							env.set_from_clone(&snap_refs[i], resample_seeds[i]);
						}
						row.write(env);
					});
			});
		});
		Ok(())
	}

	/// Selectively overwrites arbitrary `slot_indices` from single-env snapshots,
	/// resampling hidden state in parallel on Rayon without disturbing other active slots.
	#[expect(
		clippy::too_many_arguments,
		reason = "PyO3 method takes slot indices, snapshots, seeds, and all 5 preallocated arrays"
	)]
	fn load_slots<'py>(
		&mut self, py: Python<'py>, slot_indices: Vec<usize>,
		srcs: Vec<PyRef<'py, PyBalatroEnv>>, resample_seeds: Vec<Option<u64>>,
		obs: &Bound<'py, PyArrayDyn<f32>>, sel: &Bound<'py, PyArrayDyn<f32>>,
		masks: &Bound<'py, PyArrayDyn<u8>>, specs: &Bound<'py, PyArrayDyn<i32>>,
		hctx: &Bound<'py, PyArrayDyn<i32>>,
	) -> PyResult<()> {
		let k = srcs.len();
		if slot_indices.len() != k {
			return Err(PyValueError::new_err(format!(
				"slot_indices length {} != envs length {k}",
				slot_indices.len()
			)));
		}
		if resample_seeds.len() != k {
			return Err(PyValueError::new_err(format!(
				"resample_seeds length {} != envs length {k}",
				resample_seeds.len()
			)));
		}
		let n = self.envs.len();
		let mut slot_map: Vec<Option<usize>> = vec![None; n];
		for (si, &slot) in slot_indices.iter().enumerate() {
			if slot >= n {
				return Err(PyValueError::new_err(format!(
					"slot index {slot} out of range 0..{n}"
				)));
			}
			if slot_map[slot].is_some() {
				return Err(PyValueError::new_err(format!(
					"duplicate slot index {slot} in load_slots"
				)));
			}
			slot_map[slot] = Some(si);
		}
		if k == 0 {
			return Ok(());
		}
		let snap_refs: Vec<BalEnv> = srcs.iter().map(|s| s.env.clone()).collect();
		let mut out = Outputs::borrow(py, &[n], obs, sel, masks, specs, hctx)?;
		let rows = out.buffers()?.rows();
		let (pool, envs) = (&self.pool, &mut self.envs);
		py.detach(|| {
			pool.install(|| {
				envs.par_iter_mut()
					.zip(rows)
					.enumerate()
					.for_each(|(i, (env, row))| {
						if let Some(si) = slot_map[i] {
							env.set_from_clone(&snap_refs[si], resample_seeds[si]);
							row.write(env);
						}
					});
			});
		});
		Ok(())
	}

	/// Returns a standalone single-env snapshot cloned from slot `idx`.
	fn snapshot_slot(&self, idx: usize) -> PyResult<PyBalatroEnv> {
		let n = self.envs.len();
		let env = self
			.envs
			.get(idx)
			.ok_or_else(|| PyValueError::new_err(format!("slot index {idx} out of range 0..{n}")))?;
		Ok(PyBalatroEnv { env: env.clone() })
	}

	/// Returns `(state_name, ante, round, chips, blind_chips, run_won, is_terminal)` for every slot.
	fn game_statuses(&self) -> Vec<(&'static str, i32, i32, f64, f64, bool, bool)> {
		self.envs.iter().map(BalEnv::status_tuple).collect()
	}

	/// Runs the Phase E1.5/E2 zero-peeking Rust combat solver in parallel across all slots,
	/// overriding `actions` (`(num_envs,)`) and `picks` (`(num_envs, 5)`) in-place when active
	/// and `(action, picks)` genuinely changes. Set `full_combat=True` for full Regime A+B oracle
	/// mode (Phase E2 teacher); default `False` uses policy-aligned surgical guards.
	/// Set `fast_guard=True` to skip Ante `<= 2` CRN-24 discard simulation for high-throughput
	/// vectorized rollouts while retaining utility swaps, `DNA`/`Sixth`, `h==1` lethal/rescue,
	/// and `Trading Card` Disc-1.
	///
	/// Optional `weights` (`(num_envs, 6)` or `(num_envs, 8)` float64) supplies per-slot
	/// neural critic `CombatEconWeights`.
	///
	/// If `active_slots` (`(num_envs,)` uint8/bool as u8) is supplied, skips slots whose
	/// entry is `0` (already finished quota). Returns `(utility_swaps, plays, discards, reorders)`.
	#[pyo3(signature = (actions, picks, active_slots = None, full_combat = false, weights = None, fast_guard = false))]
	fn apply_combat_solver<'py>(
		&self, py: Python<'py>, actions: &Bound<'py, PyArray1<i32>>,
		picks: &Bound<'py, PyArray2<i32>>, active_slots: Option<PyReadonlyArray1<'py, u8>>,
		full_combat: bool, weights: Option<PyReadonlyArray2<'py, f64>>, fast_guard: bool,
	) -> PyResult<(usize, usize, usize, usize)> {
		let n = self.envs.len();
		let active_slice = active_slots
			.as_ref()
			.map(|a| input(a, "active_slots", &[n]))
			.transpose()?;
		let w_spec: Option<(&[f64], usize)> = match weights.as_ref() {
			Some(w_arr) => {
				let sh = w_arr.shape();
				if sh.len() != 2
					|| sh[0] != n
					|| (sh[1] != COMBAT_WEIGHT_COLS && sh[1] != COMBAT_WEIGHT_FULL_COLS)
				{
					return Err(PyValueError::new_err(format!(
						"weights has shape {sh:?}, expected [{n}, {COMBAT_WEIGHT_COLS}] or [{n}, {COMBAT_WEIGHT_FULL_COLS}]"
					)));
				}
				let s = w_arr
					.as_slice()
					.map_err(|e| PyValueError::new_err(format!("weights is not contiguous: {e}")))?;
				Some((s, sh[1]))
			}
			None => None,
		};
		let mut act_rw = borrow(actions.as_unbound(), py, &[n])?;
		let mut pk_rw = borrow(picks.as_unbound(), py, &[n, MAX_PICKS])?;
		let act_s = slice(&mut act_rw)?;
		let pk_s = slice(&mut pk_rw)?;
		let (pool, envs) = (&self.pool, &self.envs);

		let counts: Vec<u8> = py.detach(|| {
			pool.install(|| {
				envs.par_iter()
					.enumerate()
					.zip(act_s.par_iter_mut())
					.zip(pk_s.par_chunks_mut(MAX_PICKS))
					.map(|(((i, env), a_slot), pk_slot)| {
						if active_slice.is_some_and(|s| s[i] == 0) {
							return 0u8;
						}
						let mut pol_pk = [-1i32; MAX_PICKS];
						pol_pk.copy_from_slice(pk_slot);
						let row_w = w_spec.map(|(ws, cols)| &ws[i * cols..(i + 1) * cols]);
						if let Some(dec) =
							env.solve_combat_with_slice_mode(*a_slot, Some(pol_pk), full_combat, row_w, fast_guard)
							&& (dec.action != *a_slot || dec.picks != pol_pk)
						{
							*a_slot = dec.action;
							pk_slot.copy_from_slice(&dec.picks);
							match dec.kind {
								OverrideKind::UtilitySwap => 1u8,
								OverrideKind::Play => 2u8,
								OverrideKind::Discard => 3u8,
								OverrideKind::CombatReorder => 4u8,
							}
						} else {
							0u8
						}
					})
					.collect()
			})
		});

		let mut utility_swaps = 0usize;
		let mut plays = 0usize;
		let mut discards = 0usize;
		let mut reorders = 0usize;
		for c in counts {
			match c {
				1 => utility_swaps += 1,
				2 => plays += 1,
				3 => discards += 1,
				4 => reorders += 1,
				_ => {}
			}
		}
		Ok((utility_swaps, plays, discards, reorders))
	}

	/// Clones `(slot_indices[j])`, optionally resamples hidden state if `resample_seeds[j] > 0`,
	/// steps `(actions[j], picks[j])` in parallel on Rayon without mutating live slots,
	/// and writes post-step `(obs, sel, term, won)` rows for fast interior rollout probes.
	#[expect(
		clippy::too_many_arguments,
		clippy::needless_pass_by_value,
		reason = "PyO3 extracts numpy array views by value and writes preallocated output arrays"
	)]
	#[pyo3(signature = (slot_indices, actions, picks, obs, sel, term, won, resample_seeds = None))]
	fn probe_children<'py>(
		&self, py: Python<'py>, slot_indices: PyReadonlyArray1<'py, i32>,
		actions: PyReadonlyArray1<'py, i32>, picks: PyReadonlyArray2<'py, i32>,
		obs: &Bound<'py, PyArrayDyn<f32>>, sel: &Bound<'py, PyArrayDyn<f32>>,
		term: &Bound<'py, PyArrayDyn<u8>>, won: &Bound<'py, PyArrayDyn<u8>>,
		resample_seeds: Option<PyReadonlyArray1<'py, u64>>,
	) -> PyResult<()> {
		let p = slot_indices.shape().first().copied().unwrap_or(0);
		let slot_s = input(&slot_indices, "slot_indices", &[p])?;
		let act_s = input(&actions, "actions", &[p])?;
		let pk_s = input(&picks, "picks", &[p, MAX_PICKS])?;
		let rseed_s = resample_seeds
			.as_ref()
			.map(|s| input(s, "resample_seeds", &[p]))
			.transpose()?;
		let n = self.envs.len();
		for &sl in slot_s {
			if sl < 0 || (sl as usize) >= n {
				return Err(PyValueError::new_err(format!(
					"slot_indices entry {sl} out of range 0..{n}"
				)));
			}
		}
		if p == 0 {
			return Ok(());
		}
		let mut obs_rw = borrow(obs.as_unbound(), py, &[p, OBS_SIZE])?;
		let mut sel_rw = borrow(sel.as_unbound(), py, &[p, SEL_F])?;
		let mut term_rw = borrow(term.as_unbound(), py, &[p])?;
		let mut won_rw = borrow(won.as_unbound(), py, &[p])?;
		let obs_out = slice(&mut obs_rw)?;
		let sel_out = slice(&mut sel_rw)?;
		let term_out = slice(&mut term_rw)?;
		let won_out = slice(&mut won_rw)?;
		let (pool, envs) = (&self.pool, &self.envs);

		py.detach(|| {
			pool.install(|| {
				obs_out
					.par_chunks_mut(OBS_SIZE)
					.zip(sel_out.par_chunks_mut(SEL_F))
					.zip(term_out.par_iter_mut())
					.zip(won_out.par_iter_mut())
					.zip(slot_s.par_iter())
					.zip(act_s.par_iter())
					.zip(pk_s.par_chunks(MAX_PICKS))
					.enumerate()
					.for_each(
						|(j, ((((((o_row, s_row), t_out), w_out), &sl), &action), pk_row))| {
							let rseed = rseed_s
								.and_then(|rs| if rs[j] != 0 { Some(rs[j]) } else { None });
							let mut child = envs[sl as usize].clone_resampled(rseed);
							let k = pk_row.iter().take_while(|&&c| c >= 0).count();
							let info = child.step_select(action, &pk_row[..k]);
							let is_t = info.terminated != 0 || info.truncated != 0;
							*t_out = u8::from(is_t);
							*w_out = info.won;
							if !is_t {
								let mut dummy_mask = [0u8; N_ACTIONS];
								let mut dummy_specs = [0i32; N_SEL_VERBS * 3];
								let mut dummy_hctx = [0i32; HS_CTX];
								child.write_all_obs(
									o_row,
									s_row,
									&mut dummy_mask,
									&mut dummy_specs,
									&mut dummy_hctx,
								);
							}
						},
					);
			});
		});
		Ok(())
	}
}

fn infos_vec_to_dict<'py>(py: Python<'py>, infos: &[BalStepInfo]) -> PyResult<Bound<'py, PyDict>> {
	let d = PyDict::new(py);
	let f32_col = |f: fn(&BalStepInfo) -> f32| PyArray1::from_iter(py, infos.iter().map(f));
	let f64_col = |f: fn(&BalStepInfo) -> f64| PyArray1::from_iter(py, infos.iter().map(f));
	let i32_col = |f: fn(&BalStepInfo) -> i32| PyArray1::from_iter(py, infos.iter().map(f));
	let u16_col = |f: fn(&BalStepInfo) -> u16| PyArray1::from_iter(py, infos.iter().map(f));
	let u8_col = |f: fn(&BalStepInfo) -> u8| PyArray1::from_iter(py, infos.iter().map(f));
	let bool_col = |f: fn(&BalStepInfo) -> bool| PyArray1::from_iter(py, infos.iter().map(f));

	d.set_item("reward", f32_col(|s| s.reward))?;
	d.set_item("terminated", bool_col(|s| s.terminated != 0))?;
	d.set_item("truncated", bool_col(|s| s.truncated != 0))?;
	d.set_item("won", u8_col(|s| s.won))?;
	d.set_item("illegal", u8_col(|s| s.illegal))?;
	d.set_item("ante", i32_col(|s| s.ante))?;
	d.set_item("round", i32_col(|s| s.round))?;
	d.set_item("dollars", i32_col(|s| s.dollars))?;
	d.set_item("steps", i32_col(|s| s.steps))?;
	d.set_item("score", f64_col(|s| s.score))?;
	d.set_item("earned", f32_col(|s| s.earned))?;
	d.set_item("blinds", i32_col(|s| s.blinds))?;
	d.set_item("softlocks_avoided", i32_col(|s| s.softlocks_avoided))?;
	d.set_item("dead_end", i32_col(|s| s.dead_end))?;
	d.set_item("reorder_unneeded", u8_col(|s| s.reorder_unneeded))?;
	d.set_item("hand_played", i32_col(|s| s.hand_played))?;
	d.set_item("blue_seals", i32_col(|s| s.blue_seals))?;
	d.set_item("played_cards", i32_col(|s| s.played_cards))?;
	d.set_item("played_scoring", i32_col(|s| s.played_scoring))?;
	d.set_item("blue_held", i32_col(|s| s.blue_held))?;
	d.set_item("blue_played", i32_col(|s| s.blue_played))?;
	d.set_item("hs_declared", i32_col(|s| s.hs_declared))?;
	d.set_item("hand_score", f64_col(|s| s.hand_score))?;
	d.set_item("deck_drop", f32_col(|s| s.deck_drop))?;
	d.set_item("round_start", u8_col(|s| s.round_start))?;
	d.set_item("mech_flags", u16_col(|s| s.mech_flags))?;
	let metrics: Vec<f32> = infos.iter().flat_map(|s| s.deck_metrics).collect();
	d.set_item(
		"deck_metrics",
		PyArray1::from_vec(py, metrics).reshape([infos.len(), 4])?,
	)?;
	Ok(d)
}

/// Which sets of ranks hold a straight, as an int32 array `(4, 8192)`. The
/// row is `2 * four_fingers + shortcut`, and the column is a set of ranks
/// with bit `r - 2` for rank id `r` (2 to 14, the Ace). An entry is 0 if the
/// set holds no straight; otherwise bit 15 is set and the low 13 bits are
/// the ranks of the straight.
#[pyfunction]
pub fn balatro_straight_lut(py: Python<'_>) -> PyResult<Bound<'_, PyArray2<i32>>> {
	let lut = balatro::straight_lut();
	let entries = lut.as_flattened().iter().map(|&entry| i32::from(entry));
	PyArray1::from_iter(py, entries).reshape([lut.len(), lut[0].len()])
}

/// The layout of the observation: `(groups, size)`, where `groups` lists
/// `(name, offset, rows, columns)` for each group in order (it holds
/// `rows * columns` floats from `offset` on) and `size` is the length of the
/// observation, 8282.
///
/// The groups `stickers`, `hand_target`, `bounty` and `target` belong to
/// training options of `RLBalatro` that are not implemented, and are always
/// 0.
#[pyfunction]
pub fn balatro_obs_layout() -> (Vec<(&'static str, usize, usize, usize)>, usize) {
	let mut groups = Vec::with_capacity(OBS_GROUPS.len());
	let mut off = 0usize;
	for &(name, r, c) in &OBS_GROUPS {
		groups.push((name, off, r, c));
		off += r * c;
	}
	(groups, off)
}

/// The keys of the 150 jokers in the order the observation numbers them
/// (alphabetical).
#[pyfunction]
pub fn balatro_joker_keys() -> Vec<&'static str> {
	balatro::jokers_by_key().iter().map(|j| j.key()).collect()
}

/// The keys of the 32 vouchers in the order of the owned-voucher flags of
/// the `round_ctx` group (alphabetical).
#[pyfunction]
pub fn balatro_voucher_keys() -> Vec<&'static str> {
	balatro::vouchers_by_key().iter().map(|v| v.key()).collect()
}

/// The names of the 12 poker hands, from "Flush Five" to "High Card": the
/// order of the `hand_levels` group and of the hands in a step's info.
#[pyfunction]
pub fn balatro_hands() -> Vec<&'static str> {
	HandType::ALL.iter().map(|h| h.name()).collect()
}
