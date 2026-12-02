//! `G.E_MANAGER`'s base FIFO queue, trigger/blocking flags, and frame timers.

use std::ops::{Index, IndexMut};
use std::sync::OnceLock;

use super::kind::{Draw, Event};
use crate::data::Edition;
use crate::game::State;

/// Game speed (`G.SETTINGS.GAMESPEED`) the timing model assumes (the
/// game's default).
pub(crate) const GAMESPEED: f64 = 1.0;
/// Real seconds per frame (60 fps).
pub(super) const DT: f64 = 1.0 / 60.0;

/// The frames [`totals`] covers; an action that runs longer steps the rest
/// frame by frame.
const TOTALS_LEN: usize = 1 << 16;

/// `G.TIMERS.TOTAL` after `n` frames at speed factor 1, accumulated frame by
/// frame exactly like the game does.
pub(super) fn totals() -> &'static [f64] {
	static T: OnceLock<Box<[f64]>> = OnceLock::new();
	T.get_or_init(|| {
		let mut v = Vec::with_capacity(TOTALS_LEN);
		let mut t = 0.0f64;
		v.push(t);
		for _ in 1..TOTALS_LEN {
			t += DT;
			v.push(t);
		}
		v.into_boxed_slice()
	})
}

/// `G.ACC` one frame later in a speed-up state (`HAND_PLAYED`, `NEW_ROUND`).
#[inline]
pub(super) fn next_acc(acc: f64) -> f64 {
	(acc + DT * 0.2 * GAMESPEED).min(16.0)
}

/// The factor `G.ACC` speeds a frame's `TOTAL` advance up by.
#[inline]
pub(super) fn speed_factor(acc: f64) -> f64 {
	GAMESPEED + (acc.abs() - 2.0).max(0.0)
}

/// `G.ACC` after `n` frames of a speed-up state, accumulated frame by frame
/// exactly like the game does, for as long as the speed factor is exactly 1.
pub(super) fn accs() -> &'static [f64] {
	static A: OnceLock<Box<[f64]>> = OnceLock::new();
	A.get_or_init(|| {
		let mut v = Vec::new();
		let mut acc = 0.0f64;
		while speed_factor(acc) == 1.0 {
			v.push(acc);
			acc = next_acc(acc);
		}
		v.into_boxed_slice()
	})
}

/// An event's `trigger` and `delay` (in `G.TIMERS.TOTAL` seconds).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Trigger {
	/// `'immediate'`.
	Immediate,
	/// `'after'`: runs once `delay` has elapsed since first handled.
	After(f64),
	/// `'before'`: runs when first handled, completes after `delay`.
	Before(f64),
	/// `'ease'`: completes once strictly more than `delay` has elapsed.
	Ease(f64),
	/// An immediate event polling `TOTAL - start > delay` (`Card:explode`).
	Until { start: f64, delay: f64 },
	/// An immediate event polling a UI condition that holds `n` frames
	/// after its first call (measured; UI motion is not simulated).
	Frames(u32),
}

/// When a waiting event can next progress.
#[derive(Clone, Copy, Debug)]
pub(super) enum Wake {
	/// Not before `TOTAL` reaches this (`'after'`, `'before'`, `'ease'`).
	At(f64),
	/// On every frame from about this `TOTAL` on: [`Trigger::Until`] tests
	/// `TOTAL - start > delay`, which can round to either side of `start +
	/// delay`, and an immediate or [`Trigger::Frames`] event polls.
	Polls(f64),
}

impl Trigger {
	/// When an event first handled at `time` and still waiting at `now` can
	/// next progress.
	pub(super) fn wake(self, time: f64, now: f64) -> Wake {
		match self {
			Trigger::After(d) | Trigger::Before(d) | Trigger::Ease(d) => Wake::At(time + d),
			Trigger::Until { start, delay } => Wake::Polls(start + delay),
			Trigger::Immediate | Trigger::Frames(_) => Wake::Polls(now),
		}
	}
}

/// An event's `blocking` and `blockable` flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Blocks {
	/// Blocking and blockable (an `Event`'s defaults): runs in queue order.
	InOrder,
	/// Blocking but not blockable: runs even behind a blocking event, and
	/// holds back every blockable event queued after it.
	Barrier,
	/// Blockable but not blocking: later events do not wait for it.
	Background,
	/// Neither blocking nor blockable.
	Detached,
}

/// An entry of `G.E_MANAGER.queues.base`.
#[derive(Clone, Copy, Debug)]
pub(super) struct Queued {
	pub(super) event: Event,
	pub(super) trigger: Trigger,
	pub(super) blocking: bool,
	pub(super) blockable: bool,
	/// `Event.time`: when the event was first handled, once it has been.
	pub(super) time: Option<f64>,
	/// `Event.complete`.
	pub(super) done: bool,
}

/// When a new edition shows (`immediate` of `Card:set_edition`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EditionTiming {
	Immediate,
	Delayed,
}

/// Room for the events one action queues at a time.
pub(super) const QUEUE_ROOM: usize = 64;

/// The queued events in order: a buffer whose first `head` entries are
/// spent. Removing an event moves the events on its shorter side, like
/// `VecDeque::remove`, without wrapping every index. The buffer starts over
/// whenever the queue empties, and `reserve` drops the spent entries at the
/// start of each action.
#[derive(Debug)]
pub(super) struct Fifo {
	items: Vec<Queued>,
	head: usize,
}

impl Fifo {
	fn with_capacity(n: usize) -> Fifo {
		Fifo {
			items: Vec::with_capacity(n),
			head: 0,
		}
	}

	#[inline]
	pub(super) fn len(&self) -> usize {
		self.items.len() - self.head
	}

	#[inline]
	pub(super) fn is_empty(&self) -> bool {
		self.items.len() == self.head
	}

	#[inline]
	fn push_back(&mut self, q: Queued) {
		// Reclaiming the spent entries only once they are at least as many as
		// the live ones moves no more entries than it frees.
		if self.items.len() == self.items.capacity() && self.head >= self.len() {
			self.items.drain(..self.head);
			self.head = 0;
		}
		self.items.push(q);
	}

	/// Removes the `i`-th event.
	///
	/// # Panics
	///
	/// Panics if there is no `i`-th event.
	#[inline]
	pub(super) fn remove(&mut self, i: usize) {
		let len = self.len();
		assert!(i < len, "no event {i} in a queue of {len}");
		if 2 * i < len {
			if i > 0 {
				self.items
					.copy_within(self.head..self.head + i, self.head + 1);
			}
			self.head += 1;
			if self.head == self.items.len() {
				self.clear();
			}
		} else {
			self.items.remove(self.head + i);
		}
	}

	fn clear(&mut self) {
		self.items.clear();
		self.head = 0;
	}

	/// Drops the spent entries and makes room for `n` more events.
	pub(super) fn reserve(&mut self, n: usize) {
		self.items.drain(..self.head);
		self.head = 0;
		self.items.reserve(n);
	}

	fn live(&self) -> &[Queued] {
		&self.items[self.head..]
	}
}

impl Index<usize> for Fifo {
	type Output = Queued;

	#[inline]
	fn index(&self, i: usize) -> &Queued {
		&self.items[self.head + i]
	}
}

impl IndexMut<usize> for Fifo {
	#[inline]
	fn index_mut(&mut self, i: usize) -> &mut Queued {
		&mut self.items[self.head + i]
	}
}

impl Clone for Fifo {
	fn clone(&self) -> Fifo {
		Fifo {
			items: self.live().to_vec(),
			head: 0,
		}
	}

	fn clone_from(&mut self, source: &Fifo) {
		self.items.clear();
		self.items.extend_from_slice(source.live());
		self.head = 0;
	}
}

/// `G.E_MANAGER`'s base queue and the timers it runs on.
#[derive(Debug)]
pub(crate) struct EventQueue {
	pub(super) queue: Fifo,
	/// Number of non-blockable events in `queue`.
	pub(super) unblockable: u32,
	/// `G.TIMERS.TOTAL`.
	pub(super) total: f64,
	/// Frames since the current action started.
	pub(super) frames: u32,
	/// `total == totals()[frames]` (no speed-up so far in this action).
	pub(super) on_table: bool,
	/// `G.ACC` / `G.ACC_state`.
	pub(super) acc: f64,
	pub(super) acc_state: State,
}

impl EventQueue {
	pub(crate) fn new() -> EventQueue {
		EventQueue {
			queue: Fifo::with_capacity(QUEUE_ROOM),
			unblockable: 0,
			total: 0.0,
			frames: 0,
			on_table: true,
			acc: 0.0,
			acc_state: State::BlindSelect,
		}
	}

	pub(crate) fn clear(&mut self) {
		self.queue.clear();
		self.unblockable = 0;
	}

	pub(crate) fn take_pending(&mut self) -> Vec<Event> {
		self.unblockable = 0;
		let events = self.queue.live().iter().map(|q| q.event).collect();
		self.queue.clear();
		events
	}

	/// `G.E_MANAGER:add_event(Event({func = ...}))` (immediate, blocking).
	#[inline]
	pub(crate) fn push(&mut self, e: Event) {
		self.push_event(e, Trigger::Immediate, Blocks::InOrder);
	}

	#[inline]
	pub(crate) fn push_event(&mut self, event: Event, trigger: Trigger, blocks: Blocks) {
		let (blocking, blockable) = match blocks {
			Blocks::InOrder => (true, true),
			Blocks::Barrier => (true, false),
			Blocks::Background => (false, true),
			Blocks::Detached => (false, false),
		};
		if !blockable {
			self.unblockable += 1;
		}
		self.queue.push_back(Queued {
			event,
			trigger,
			blocking,
			blockable,
			time: None,
			done: false,
		});
	}

	/// `draw_card(from, to, ..., delay)`: a `'before'` event.
	#[inline]
	pub(crate) fn draw(&mut self, draw: Draw, delay: f64) {
		self.push_before(delay, Event::DrawCard(draw));
	}

	#[inline]
	pub(crate) fn push_after(&mut self, d: f64, e: Event) {
		self.push_event(e, Trigger::After(d), Blocks::InOrder);
	}

	#[inline]
	pub(crate) fn push_before(&mut self, d: f64, e: Event) {
		self.push_event(e, Trigger::Before(d), Blocks::InOrder);
	}

	/// `delay(t)`, and any purely visual `'after'` event (kept for its
	/// timing).
	#[inline]
	pub(crate) fn delay(&mut self, d: f64) {
		self.push_event(Event::Wait, Trigger::After(d), Blocks::InOrder);
	}

	/// A blocking event with no game effect (`trigger`, `delay`).
	#[inline]
	pub(crate) fn wait(&mut self, t: Trigger) {
		self.push_event(Event::Wait, t, Blocks::InOrder);
	}

	/// A non-blockable (but blocking) event with no game effect: holds back
	/// every event queued after it.
	#[inline]
	pub(crate) fn barrier(&mut self, t: Trigger) {
		self.push_event(Event::Wait, t, Blocks::Barrier);
	}

	/// `update_hand_text({delay = d}, ...)`.
	#[inline]
	pub(crate) fn hand_text(&mut self, d: f64) {
		self.wait(Trigger::Before(d));
	}

	/// `update_hand_text({immediate = true, delay = d}, ...)` (non-blockable).
	#[inline]
	pub(crate) fn hand_text_immediate(&mut self, d: f64) {
		self.barrier(Trigger::Before(d));
	}

	/// `highlight_card(card, ...)`.
	#[inline]
	pub(crate) fn highlight(&mut self) {
		self.wait(Trigger::Before(0.1));
	}

	/// The events `Card:set_edition(edition, immediate)` queues (not silent).
	pub(crate) fn edition_fx(&mut self, e: Option<Edition>, timing: EditionTiming) {
		if e.is_none() {
			return;
		}
		match timing {
			EditionTiming::Immediate => self.barrier(Trigger::After(0.0)),
			EditionTiming::Delayed => self.delay(0.2),
		}
		self.delay(0.1);
	}

	/// `card_eval_status_text(card, ...)` with an explicit base `delay`: a
	/// `'before'` event of `delay*1.25`.
	#[inline]
	pub(crate) fn status_text(&mut self, delay: f64) {
		self.wait(Trigger::Before(delay * 1.25));
	}

	/// `card_eval_status_text(card, 'extra', ...)` without `extra.delay`.
	#[inline]
	pub(crate) fn status_extra(&mut self) {
		self.status_text(0.75);
	}

	/// `Card:start_dissolve(colours, silent, dissolve_time_fac)`.
	pub(crate) fn start_dissolve_scaled(&mut self, id: u32, time_factor: f64) {
		let dt = 0.7 * time_factor;
		self.push_event(
			Event::RemoveCard { id },
			Trigger::After(1.05 * dt),
			Blocks::Barrier,
		);
		self.barrier(Trigger::After(1.051 * dt));
	}

	#[inline]
	pub(crate) fn start_dissolve(&mut self, id: u32) {
		self.start_dissolve_scaled(id, 1.0);
	}

	/// `Card:shatter()`.
	pub(crate) fn shatter(&mut self, id: u32) {
		let dt = 0.7;
		self.push_event(
			Event::RemoveCard { id },
			Trigger::After(0.55 * dt),
			Blocks::Barrier,
		);
		self.barrier(Trigger::After(0.51 * dt));
	}

	/// `Card:explode()`.
	pub(crate) fn explode(&mut self, id: u32) {
		let et = 1.3 * GAMESPEED.sqrt();
		self.barrier(Trigger::Until {
			start: self.total,
			delay: 1.5 * et,
		});
		self.push_event(
			Event::RemoveCard { id },
			Trigger::After(1.5 * et),
			Blocks::Barrier,
		);
	}

	/// `Card:start_materialize(colours, silent, timefac)`: only its timing.
	pub(crate) fn materialize(&mut self, time_factor: f64) {
		let dt = 0.6 * time_factor;
		self.barrier(Trigger::After(0.5 * dt));
		self.barrier(Trigger::Ease(dt));
		self.barrier(Trigger::After(1.05 * dt));
	}
}

impl Clone for EventQueue {
	fn clone(&self) -> EventQueue {
		EventQueue {
			queue: self.queue.clone(),
			..*self
		}
	}

	fn clone_from(&mut self, source: &EventQueue) {
		let EventQueue {
			queue,
			unblockable,
			total,
			frames,
			on_table,
			acc,
			acc_state,
		} = self;
		queue.clone_from(&source.queue);
		*unblockable = source.unblockable;
		*total = source.total;
		*frames = source.frames;
		*on_table = source.on_table;
		*acc = source.acc;
		*acc_state = source.acc_state;
	}
}

#[cfg(test)]
mod tests {
	use super::*;

	#[test]
	fn a_queue_that_never_empties_keeps_its_buffer_bounded() {
		let mut events = EventQueue::new();
		events.push(Event::Wait);
		for _ in 0..10_000 {
			events.queue.reserve(QUEUE_ROOM);
			events.push(Event::Wait);
			events.queue.remove(0);
		}
		assert_eq!(events.queue.len(), 1);
		assert!(events.queue.items.capacity() <= 4 * QUEUE_ROOM);
	}
}
