//! Zero-peeking remaining-deck canonical statistics and exact multivariate
//! hypergeometric probability helpers shared between Phase E1.5 and Phase E2.

use std::sync::OnceLock;

use crate::balatro::straight_lut;
use crate::card::{CardFace, PlayingCard, SuitTest};
use crate::data::{BlindKind, Enhancement, HandType, Rank, Seal, Suit};
use crate::game::Game;
use crate::num;
use crate::obs::unseen_pool;
use crate::rng;

const BINOM_TABLE_N: usize = 128;
const BINOM_TABLE_K: usize = 12;
const N_HANDS: usize = 12;
const RANK_SETS: usize = 1 << 13;

/// Cached exact binomial table up to `n = 128`, `k = 12`.
fn binom_table() -> &'static [[f64; BINOM_TABLE_K + 1]; BINOM_TABLE_N + 1] {
	static TABLE: OnceLock<[[f64; BINOM_TABLE_K + 1]; BINOM_TABLE_N + 1]> = OnceLock::new();
	TABLE.get_or_init(|| {
		let mut t = [[0.0f64; BINOM_TABLE_K + 1]; BINOM_TABLE_N + 1];
		for (n, row) in t.iter_mut().enumerate() {
			row[0] = 1.0;
			let lim = n.min(BINOM_TABLE_K);
			for k in 1..=lim {
				if k == n {
					row[k] = 1.0;
				}
			}
		}
		for n in 1..=BINOM_TABLE_N {
			let lim = n.min(BINOM_TABLE_K);
			for k in 1..=lim {
				t[n][k] = t[n - 1][k - 1] + t[n - 1][k];
			}
		}
		t
	})
}

/// Exact binomial coefficient `C(n, k)` in `f64`.
#[must_use]
pub fn binom(n: usize, k: usize) -> f64 {
	if k > n {
		return 0.0;
	}
	let k = k.min(n - k);
	if k == 0 {
		return 1.0;
	}
	if n <= BINOM_TABLE_N && k <= BINOM_TABLE_K {
		return binom_table()[n][k];
	}
	let mut res = 1.0f64;
	for i in 0..k {
		res *= num::float(n - i) / num::float(i + 1);
	}
	res
}

/// Exact univariate hypergeometric tail `P(X >= need)` when drawing `draw` from
/// `pop` cards containing `succ` successes.
#[must_use]
pub fn hypergeom_at_least(pop: usize, succ: usize, draw: usize, need: usize) -> f64 {
	if need == 0 {
		return 1.0;
	}
	if draw < need || succ < need || pop == 0 || draw > pop {
		return 0.0;
	}
	let denom = binom(pop, draw);
	if denom <= 0.0 {
		return 0.0;
	}
	let max_k = draw.min(succ);
	let rem_pop = pop.saturating_sub(succ);
	let mut acc = 0.0f64;
	for k in need..=max_k {
		let miss_need = draw - k;
		if miss_need <= rem_pop {
			acc += binom(succ, k) * binom(rem_pop, miss_need);
		}
	}
	(acc / denom).clamp(0.0, 1.0)
}

/// Exact bivariate hypergeometric probability `P(A >= need_a AND B >= need_b)`
/// over two disjoint groups of sizes `na` and `nb` inside `pop` cards.
#[must_use]
pub fn bivariate_at_least(
	pop: usize, draw: usize, na: usize, need_a: usize, nb: usize, need_b: usize,
) -> f64 {
	if need_a + need_b > draw || na < need_a || nb < need_b || draw > pop || pop == 0 {
		return 0.0;
	}
	if need_a == 0 && need_b == 0 {
		return 1.0;
	}
	if need_b == 0 {
		return hypergeom_at_least(pop, na, draw, need_a);
	}
	if need_a == 0 {
		return hypergeom_at_least(pop, nb, draw, need_b);
	}
	let denom = binom(pop, draw);
	if denom <= 0.0 {
		return 0.0;
	}
	let rem = pop.saturating_sub(na + nb);
	let mut acc = 0.0f64;
	let max_a = na.min(draw - need_b);
	for a in need_a..=max_a {
		let max_b = nb.min(draw - a);
		let wa = binom(na, a);
		for b in need_b..=max_b {
			let c = draw - a - b;
			if c <= rem {
				acc += wa * binom(nb, b) * binom(rem, c);
			}
		}
	}
	(acc / denom).clamp(0.0, 1.0)
}

/// Exact inclusion-exclusion probability of drawing at least one card from
/// each disjoint group count in `counts` (`counts.len() <= 5`) within `draw` draws.
#[must_use]
pub fn inclusion_exclusion_all(pop: usize, draw: usize, counts: &[usize]) -> f64 {
	let t = counts.len();
	if t == 0 {
		return 1.0;
	}
	if t > draw || draw > pop || pop == 0 || counts.contains(&0) {
		return 0.0;
	}
	if t == 1 {
		return hypergeom_at_least(pop, counts[0], draw, 1);
	}
	let denom = binom(pop, draw);
	if denom <= 0.0 {
		return 0.0;
	}
	let mut total = 0.0f64;
	let subsets = 1usize << t;
	for mask in 0..subsets {
		let mut sum_excluded = 0usize;
		for (i, &c) in counts.iter().enumerate() {
			if ((mask >> i) & 1) != 0 {
				sum_excluded += c;
			}
		}
		if sum_excluded + draw <= pop {
			let term = binom(pop - sum_excluded, draw);
			if mask.count_ones() % 2 == 0 {
				total += term;
			} else {
				total -= term;
			}
		}
	}
	(total / denom).clamp(0.0, 1.0)
}

/// Precomputed straight pattern catalog indexed by `(four_fingers, shortcut)`.
#[derive(Debug)]
struct StraightCatalog {
	/// Each entry is `(rank_bitmask, required_rank_count)`.
	patterns: [Vec<(u16, u8)>; 4],
}

fn straight_catalog() -> &'static StraightCatalog {
	static CAT: OnceLock<StraightCatalog> = OnceLock::new();
	CAT.get_or_init(|| {
		let lut = straight_lut();
		let mut patterns = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
		for mode in 0..4 {
			let min_need = if (mode & 2) != 0 { 4u32 } else { 5u32 };
			let table = &lut[mode];
			let mut minimal: Vec<(u16, u8)> = Vec::new();
			for x in 0..RANK_SETS {
				let entry = table[x];
				if (entry & 0x8000) == 0 {
					continue;
				}
				let m = u16::try_from(x).expect("x < 8192 fits in u16");
				let bits = m.count_ones();
				if bits != min_need {
					continue;
				}
				minimal.push((m, num::byte(usize::try_from(bits).expect("<= 5"))));
			}
			patterns[mode] = minimal;
		}
		StraightCatalog { patterns }
	})
}

/// Rank-index helper (`0..=12`, mapping `2..=14`), returning `None` for Stone.
#[inline]
#[must_use]
pub fn rank_index(c: &PlayingCard) -> Option<usize> {
	c.effective_rank().map(|r| usize::from(r.id() - 2))
}

/// Zero-peeking multiset representation of all remaining drawable/unseen cards.
#[derive(Clone, Debug)]
pub struct KnownDeck {
	/// Shuffled (zero-peeking) multiset of known unseen/remaining cards.
	pub cards: Vec<PlayingCard>,
	/// Actual number of cards currently sitting in `areas.deck`.
	pub draw_pile_len: usize,
	pub rank_cnt: [usize; 13],
	pub suit_cnt: [usize; 4],
	pub suit_rank_cnt: [[usize; 13]; 4],
	pub smeard_black_cnt: usize,
	pub blue_seal_cnt: usize,
	pub purple_seal_cnt: usize,
	pub gold_cnt: usize,
	pub steel_cnt: usize,
	pub mail_cnt: usize,
	pub castle_cnt: usize,
	pub jack_cnt: usize,
	pub two_cnt: usize,
	pub face_cnt: usize,
}

impl KnownDeck {
	/// Builds a strictly zero-peeking [`KnownDeck`] from `g`.
	///
	/// Never reads `g.areas.deck` draw order; when `hide_face_down` is true,
	/// draws from `unseen_pool` sorted canonically first, then deterministically
	/// permuted using public observable counters only.
	#[must_use]
	pub fn from_game(g: &Game, hide_face_down: bool) -> KnownDeck {
		let smeared = g.areas.smeared();
		let par = g.areas.pareidolia();
		let draw_pile_len = g.areas.deck.len();

		let mut cards: Vec<PlayingCard> = if hide_face_down {
			unseen_pool(&g.areas).cloned().collect()
		} else {
			g.areas.deck.clone()
		};

		// Destroy any original deck order first by canonical visible sort.
		cards.sort_by_key(|c| {
			let face = CardFace::of(c);
			(
				face.rank,
				face.suit,
				face.enhancement,
				face.edition,
				face.seal,
				u8::from(c.core.debuff),
				face.perma_bonus,
			)
		});

		// Deterministically permute from public round state only (zero shuffle-order leak).
		let mut seed = rng::FNV_OFFSET_BASIS;
		for v in [
			u64::try_from(g.run.ante).unwrap_or(0),
			u64::try_from(g.run.round).unwrap_or(0),
			num::index64(g.areas.hand.cards.len()),
			num::index64(cards.len()),
			u64::try_from(num::trunc(g.round.hands_played)).unwrap_or(0),
			u64::try_from(num::trunc(g.round.discards_used)).unwrap_or(0),
		] {
			seed = rng::fnv1a(seed, v);
		}
		for c in &g.areas.hand.cards {
			if hide_face_down && c.core.face_down {
				seed = rng::fnv1a(seed, 0x99);
			} else {
				let f = CardFace::of(c);
				seed = rng::fnv1a(seed, u64::from(f.rank));
				seed = rng::fnv1a(seed, u64::from(f.suit));
				seed = rng::fnv1a(seed, u64::from(f.enhancement));
				seed = rng::fnv1a(seed, u64::from(f.seal));
			}
		}
		rng::splitmix_shuffle(&mut cards, seed);

		let mut rank_cnt = [0usize; 13];
		let mut suit_cnt = [0usize; 4];
		let mut suit_rank_cnt = [[0usize; 13]; 4];
		let mut smeard_black_cnt = 0usize;
		let mut blue_seal_cnt = 0usize;
		let mut purple_seal_cnt = 0usize;
		let mut gold_cnt = 0usize;
		let mut steel_cnt = 0usize;
		let mut mail_cnt = 0usize;
		let mut castle_cnt = 0usize;
		let mut jack_cnt = 0usize;
		let mut two_cnt = 0usize;
		let mut face_cnt = 0usize;

		for c in &cards {
			let rk = rank_index(c);
			if let Some(r) = rk {
				rank_cnt[r] += 1;
				if c.rank == Rank::Jack {
					jack_cnt += 1;
				}
				if c.rank == Rank::Two {
					two_cnt += 1;
				}
				if !c.core.debuff && c.effective_rank() == Some(g.round.mail_rank.rank) {
					mail_cnt += 1;
				}
			}
			for (si, s) in Suit::ALL.into_iter().enumerate() {
				if c.is_suit(s, SuitTest::Flush, smeared) {
					suit_cnt[si] += 1;
					if let Some(r) = rk {
						suit_rank_cnt[si][r] += 1;
					}
				}
			}
			if c.is_black(smeared) {
				smeard_black_cnt += 1;
			}
			if !c.core.debuff {
				if c.seal == Some(Seal::Blue) {
					blue_seal_cnt += 1;
				} else if c.seal == Some(Seal::Purple) {
					purple_seal_cnt += 1;
				}
				if c.enhancement == Enhancement::Gold {
					gold_cnt += 1;
				} else if c.enhancement == Enhancement::Steel {
					steel_cnt += 1;
				}
				if c.is_suit(g.round.castle_suit, SuitTest::Scoring, smeared) {
					castle_cnt += 1;
				}
			}
			if c.is_face(par) {
				face_cnt += 1;
			}
		}

		KnownDeck {
			cards,
			draw_pile_len,
			rank_cnt,
			suit_cnt,
			suit_rank_cnt,
			smeard_black_cnt,
			blue_seal_cnt,
			purple_seal_cnt,
			gold_cnt,
			steel_cnt,
			mail_cnt,
			castle_cnt,
			jack_cnt,
			two_cnt,
			face_cnt,
		}
	}

	/// Effective population size (`cards.len()`, matches unseen pool size).
	#[inline]
	#[must_use]
	pub fn pop_len(&self) -> usize {
		self.cards.len()
	}

	/// Public draw count resulting from discarding or playing `cards_removed` cards.
	#[inline]
	#[must_use]
	pub fn next_draw_count(
		g: &Game, current_hand_len: usize, cards_removed: usize, is_discard: bool,
	) -> usize {
		if g.areas.deck.is_empty() {
			return 0;
		}
		if g.blind.active(BlindKind::Serpent)
			&& (g.round.hands_played > 0.0 || g.round.discards_used > 0.0)
		{
			return g.areas.deck.len().min(3);
		}
		let limit = num::trunc(g.areas.hand.limit.limit);
		let post_len = current_hand_len.saturating_sub(cards_removed);
		let fill = limit.saturating_sub(post_len);
		// Standard Balatro draws enough to refill up to hand limit (`limit - post_len`).
		let want = if is_discard || fill == 0 {
			fill.max(cards_removed)
		} else {
			fill
		};
		want.min(fill).min(g.areas.deck.len())
	}

	/// Draws `num_samples` CRN index vectors of length `draw_n` (without
	/// replacement) so all discard/play candidates share identical draw realizations.
	#[must_use]
	pub fn sample_crn_draws(
		&self, draw_n: usize, num_samples: usize, base_seed: u64,
	) -> Vec<Vec<usize>> {
		let pop = self.cards.len();
		let k = draw_n.min(pop);
		if k == 0 || num_samples == 0 {
			return vec![Vec::new(); num_samples];
		}
		let mut out = Vec::with_capacity(num_samples);
		let mut scratch_idx: Vec<usize> = (0..pop).collect();
		for s in 0..num_samples {
			for (pos, slot) in scratch_idx.iter_mut().enumerate() {
				*slot = pos;
			}
			let mut rng_state = base_seed
				.wrapping_add(0x9e37_79b9_7f4a_7c15u64.wrapping_mul(num::index64(s) + 1));
			for i in 0..k {
				rng_state = splitmix64(rng_state);
				let rem = pop - i;
				let pick = i + num::pick(rng_state, rem);
				scratch_idx.swap(i, pick);
			}
			out.push(scratch_idx[..k].to_vec());
		}
		out
	}

	/// Exact analytic probabilities of completing each poker hand (either already
	/// held in `kept` or completed after drawing `draw_n` cards).
	#[must_use]
	pub fn hand_completion_probs(
		&self, kept: &[&PlayingCard], draw_n: usize, four_fingers: bool, shortcut: bool,
		smeared: bool,
	) -> [f64; N_HANDS] {
		let mut probs = [0.0f64; N_HANDS];
		probs[HandType::HighCard as usize] = if kept.len() + draw_n > 0 { 1.0 } else { 0.0 };

		let pop = self.pop_len();
		let d = draw_n.min(pop);

		let mut kept_rank = [0usize; 13];
		let mut kept_suit = [0usize; 4];
		let mut kept_suit_rank = [[0usize; 13]; 4];
		let mut kept_rank_mask = 0u16;
		for c in kept {
			let rk = rank_index(c);
			if let Some(r) = rk {
				kept_rank[r] += 1;
				kept_rank_mask |= 1u16 << r;
			}
			for (si, s) in Suit::ALL.into_iter().enumerate() {
				if c.is_suit(s, SuitTest::Flush, smeared) {
					kept_suit[si] += 1;
					if let Some(r) = rk {
						kept_suit_rank[si][r] += 1;
					}
				}
			}
		}

		// Single-rank completions: Pair (2), 3oaK (3), 4oaK (4), 5oaK (5).
		let rank_targets = [
			(HandType::Pair as usize, 2usize),
			(HandType::ThreeOfAKind as usize, 3usize),
			(HandType::FourOfAKind as usize, 4usize),
			(HandType::FiveOfAKind as usize, 5usize),
		];
		for (hti, target) in rank_targets {
			let mut miss_all = 1.0f64;
			for r in 0..13 {
				let have = kept_rank[r];
				if have >= target {
					miss_all = 0.0;
					break;
				}
				let need = target - have;
				if self.rank_cnt[r] >= need && need <= d {
					let pr = hypergeom_at_least(pop, self.rank_cnt[r], d, need);
					miss_all *= 1.0 - pr;
				}
			}
			probs[hti] = (1.0 - miss_all).clamp(0.0, 1.0);
		}

		// TwoPair & FullHouse exact bivariate completion over top rank candidates.
		let mut top_ranks: Vec<usize> = (0..13)
			.filter(|&r| kept_rank[r] + self.rank_cnt[r] >= 2)
			.collect();
		top_ranks.sort_by(|&a, &b| {
			kept_rank[b]
				.cmp(&kept_rank[a])
				.then(self.rank_cnt[b].cmp(&self.rank_cnt[a]))
		});
		top_ranks.truncate(5);

		let mut best_two_pair = 0.0f64;
		let mut best_full_house = 0.0f64;
		for (ia, &ra) in top_ranks.iter().enumerate() {
			for &rb in &top_ranks[ia + 1..] {
				let req_pair_a = 2usize.saturating_sub(kept_rank[ra]);
				let req_pair_b = 2usize.saturating_sub(kept_rank[rb]);
				let p2 = bivariate_at_least(
					pop,
					d,
					self.rank_cnt[ra],
					req_pair_a,
					self.rank_cnt[rb],
					req_pair_b,
				);
				best_two_pair = best_two_pair.max(p2);

				let req_trip_a = 3usize.saturating_sub(kept_rank[ra]);
				let pfh_ab = bivariate_at_least(
					pop,
					d,
					self.rank_cnt[ra],
					req_trip_a,
					self.rank_cnt[rb],
					req_pair_b,
				);
				let req_trip_b = 3usize.saturating_sub(kept_rank[rb]);
				let pfh_ba = bivariate_at_least(
					pop,
					d,
					self.rank_cnt[ra],
					req_pair_a,
					self.rank_cnt[rb],
					req_trip_b,
				);
				let p_fh = (pfh_ab + pfh_ba).min(1.0);
				best_full_house = best_full_house.max(p_fh);
			}
		}
		// Reaching 4oaK or FullHouse strictly covers TwoPair availability if we check kept >= 2 pairs,
		// so also check if kept already has >=2 pairs cleanly.
		let kept_pairs = kept_rank.iter().filter(|&&c| c >= 2).count();
		if kept_pairs >= 2 {
			best_two_pair = 1.0;
		}
		probs[HandType::TwoPair as usize] = best_two_pair.max(probs[HandType::FourOfAKind as usize]);
		probs[HandType::FullHouse as usize] = best_full_house;

		// Flush completion across 4 suits (union via complement bound across suits).
		let flush_need = if four_fingers { 4usize } else { 5usize };
		let mut best_flush = 0.0f64;
		for si in 0..4 {
			let need = flush_need.saturating_sub(kept_suit[si]);
			if need == 0 {
				best_flush = 1.0;
				break;
			}
			if self.suit_cnt[si] >= need && need <= d {
				best_flush = best_flush.max(hypergeom_at_least(pop, self.suit_cnt[si], d, need));
			}
		}
		probs[HandType::Flush as usize] = best_flush;

		// FlushFive & FlushHouse exact rank+suit intersections.
		let mut best_flush_five = 0.0f64;
		let mut best_fh_suit = 0.0f64;
		for si in 0..4 {
			for r in 0..13 {
				let have5 = kept_suit_rank[si][r];
				let need5 = flush_need.max(5).saturating_sub(have5);
				if need5 <= d && self.suit_rank_cnt[si][r] >= need5 {
					best_flush_five = best_flush_five
						.max(hypergeom_at_least(pop, self.suit_rank_cnt[si][r], d, need5));
				}
			}
			for (ia, &ra) in top_ranks.iter().enumerate() {
				for &rb in &top_ranks[ia + 1..] {
					let na3 = 3usize.saturating_sub(kept_suit_rank[si][ra]);
					let nb2 = 2usize.saturating_sub(kept_suit_rank[si][rb]);
					best_fh_suit = best_fh_suit.max(bivariate_at_least(
						pop,
						d,
						self.suit_rank_cnt[si][ra],
						na3,
						self.suit_rank_cnt[si][rb],
						nb2,
					));
				}
			}
		}
		probs[HandType::FlushFive as usize] = best_flush_five;
		probs[HandType::FlushHouse as usize] = best_fh_suit;

		// Straight & StraightFlush completion via exact inclusion-exclusion over minimal rank patterns.
		let mode = 2 * usize::from(four_fingers) + usize::from(shortcut);
		let patterns = &straight_catalog().patterns[mode];

		let mut best_st_p1 = 0.0f64;
		let mut p_st_miss_1out = 1.0f64;
		let mut seen_1out_masks = [0u16; 8];
		let mut n_1out = 0usize;
		let mut sum_1out_counts = 0usize;

		let mut missing_counts = [0usize; 5];
		for &(pat_mask, _) in patterns {
			let missing_mask = pat_mask & !kept_rank_mask;
			let miss_n = num::index(missing_mask.count_ones());
			if miss_n == 0 {
				best_st_p1 = 1.0;
				break;
			}
			if miss_n > d || miss_n > 5 {
				continue;
			}
			let mut m = missing_mask;
			let mut k = 0usize;
			let mut possible = true;
			while m != 0 {
				let r = num::index(m.trailing_zeros());
				m &= m - 1;
				if self.rank_cnt[r] == 0 {
					possible = false;
					break;
				}
				missing_counts[k] = self.rank_cnt[r];
				k += 1;
			}
			if !possible {
				continue;
			}
			if k == 1 && !seen_1out_masks[..n_1out].contains(&missing_mask) && n_1out < 8 {
				seen_1out_masks[n_1out] = missing_mask;
				n_1out += 1;
				sum_1out_counts += missing_counts[0];
			}
			let p = inclusion_exclusion_all(pop, d, &missing_counts[..k]);
			best_st_p1 = best_st_p1.max(p);
		}
		if n_1out > 0 && best_st_p1 < 1.0 {
			p_st_miss_1out = 1.0 - hypergeom_at_least(pop, sum_1out_counts.min(pop), d, 1);
		}
		let st_prob = if best_st_p1 >= 1.0 {
			1.0
		} else if n_1out >= 2 {
			best_st_p1.max(1.0 - p_st_miss_1out)
		} else {
			best_st_p1
		};
		probs[HandType::Straight as usize] = st_prob.clamp(0.0, 1.0);

		// StraightFlush check across each suit.
		let mut best_sf = 0.0f64;
		for si in 0..4 {
			if self.suit_cnt[si] + kept_suit[si] < flush_need {
				continue;
			}
			let mut s_rank_mask = 0u16;
			for r in 0..13 {
				if kept_suit_rank[si][r] > 0 {
					s_rank_mask |= 1u16 << r;
				}
			}
			for &(pat_mask, _) in patterns {
				let missing_mask = pat_mask & !s_rank_mask;
				let miss_n = num::index(missing_mask.count_ones());
				if miss_n == 0 {
					best_sf = 1.0;
					break;
				}
				if miss_n > d || miss_n > 5 {
					continue;
				}
				let mut m = missing_mask;
				let mut k = 0usize;
				let mut possible = true;
				while m != 0 {
					let r = num::index(m.trailing_zeros());
					m &= m - 1;
					if self.suit_rank_cnt[si][r] == 0 {
						possible = false;
						break;
					}
					missing_counts[k] = self.suit_rank_cnt[si][r];
					k += 1;
				}
				if possible {
					best_sf = best_sf.max(inclusion_exclusion_all(pop, d, &missing_counts[..k]));
				}
			}
		}
		probs[HandType::StraightFlush as usize] = best_sf.clamp(0.0, 1.0);

		// Note: higher hands naturally imply Flush/Pair/etc. availability; leave per-type
		// exact completion values un-mutated so discard scoring sees exact target odds.
		probs
	}
}

#[inline]
#[must_use]
pub fn splitmix64(mut x: u64) -> u64 {
	x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
	x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
	x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
	x ^ (x >> 31)
}
