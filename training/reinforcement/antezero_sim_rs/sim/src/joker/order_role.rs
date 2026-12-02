//! What each joker does that its place among the jokers can change: the
//! table behind the rule that masks needless joker reorders
//! (`balatro::order_mask`). It summarizes the effects of this module, so a
//! changed effect needs its role checked here.

use crate::data::Joker;

/// What a joker does that its place among the jokers can change.
#[derive(Clone, Copy)]
pub(crate) struct OrderRole {
	/// Its mult operation, and the scoring pass it happens in.
	pub(crate) mult: Option<(Pass, Op)>,
	pub(crate) special: Option<Special>,
	pub(crate) money: Option<Money>,
	pub(crate) at_blind: Option<BlindAct>,
}

/// A scoring pass: each joker in order, for each card in the first two.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Pass {
	/// Each scored card, then the jokers on it.
	Played,
	/// Each card held in hand, then the jokers on it.
	Held,
	/// The joker area: each joker's edition and main effect.
	Main,
}

/// How a joker changes the mult. Adding and multiplying do not commute, and
/// two multiplications in different orders can round differently.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Op {
	Add,
	Mul,
}

/// A joker's use of money in the joker pass.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Money {
	Pays,
	Reads,
}

/// What a joker does when a blind is set.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum BlindAct {
	/// It destroys the joker to its right (Ceremonial Dagger).
	SlicesRight,
	/// It acts, and another joker acting first can change that.
	Acts,
	/// It acts like [`BlindAct::Acts`], and so does a Brainstorm or
	/// Blueprint copying it.
	ActsWhenCopied,
}

/// The rest of what a joker does that depends on places.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Special {
	/// It copies another joker by place (Blueprint, Brainstorm).
	Copies,
	/// It multiplies the mult after each Uncommon joker (Baseball Card).
	BoostsUncommon,
	/// It changes the played cards before they score.
	EditsPlayed,
	/// It creates a consumable when a hand is played, if there is room.
	CreatesConsumable,
	/// It doubles the odds while it lasts, and a perishable one can run out
	/// in the middle of the round's end (Oops! All 6s).
	DoublesOdds,
	/// It rolls the odds at the round's end (Gros Michel, Cavendish).
	RollsAtRoundEnd,
}

impl OrderRole {
	const NONE: OrderRole = OrderRole {
		mult: None,
		special: None,
		money: None,
		at_blind: None,
	};

	const fn mult(pass: Pass, op: Op) -> OrderRole {
		OrderRole {
			mult: Some((pass, op)),
			..OrderRole::NONE
		}
	}

	const fn special(special: Special) -> OrderRole {
		OrderRole {
			special: Some(special),
			..OrderRole::NONE
		}
	}
}

/// Every joker's role, from its effects in this module. A joker that scales
/// counts with its operation even before it has grown.
#[expect(
	clippy::too_many_lines,
	reason = "one exhaustive match over every joker, so a new joker cannot be left out"
)]
pub(crate) const fn order_role(j: Joker) -> OrderRole {
	use Joker as J;
	use Op::{Add, Mul};
	use Pass::{Held, Main, Played};
	match j {
		J::Blueprint | J::Brainstorm => OrderRole::special(Special::Copies),
		J::Baseball => OrderRole::special(Special::BoostsUncommon),
		J::Oops => OrderRole::special(Special::DoublesOdds),
		J::Smiley
		| J::Scholar
		| J::WalkieTalkie
		| J::Fibonacci
		| J::EvenSteven
		| J::GreedyJoker
		| J::LustyJoker
		| J::WrathfulJoker
		| J::GluttenousJoker
		| J::OnyxAgate => OrderRole::mult(Played, Add),
		J::Photograph | J::Idol | J::Triboulet | J::Bloodstone | J::Ancient => {
			OrderRole::mult(Played, Mul)
		}
		J::ShootTheMoon | J::RaisedFist => OrderRole::mult(Held, Add),
		J::Baron => OrderRole::mult(Held, Mul),
		J::Joker
		| J::Jolly
		| J::Zany
		| J::Mad
		| J::Crazy
		| J::Droll
		| J::Half
		| J::Abstract
		| J::MysticSummit
		| J::Misprint
		| J::Supernova
		| J::Erosion
		| J::FortuneTeller
		| J::Swashbuckler
		| J::Trousers
		| J::RideTheBus
		| J::Flash
		| J::Popcorn
		| J::GreenJoker
		| J::RedCard => OrderRole::mult(Main, Add),
		J::GrosMichel => OrderRole {
			special: Some(Special::RollsAtRoundEnd),
			..OrderRole::mult(Main, Add)
		},
		J::Bootstraps => OrderRole {
			money: Some(Money::Reads),
			..OrderRole::mult(Main, Add)
		},
		J::Ceremonial => OrderRole {
			at_blind: Some(BlindAct::SlicesRight),
			..OrderRole::mult(Main, Add)
		},
		J::LoyaltyCard
		| J::Duo
		| J::Trio
		| J::Family
		| J::Order
		| J::Tribe
		| J::Acrobat
		| J::FlowerPot
		| J::SeeingDouble
		| J::Blackboard
		| J::Stencil
		| J::CardSharp
		| J::SteelJoker
		| J::DriversLicense
		| J::Caino
		| J::Constellation
		| J::Hologram
		| J::Obelisk
		| J::LuckyCat
		| J::Glass
		| J::Ramen
		| J::Campfire
		| J::Yorick
		| J::HitTheRoad
		| J::Throwback => OrderRole::mult(Main, Mul),
		J::Cavendish => OrderRole {
			special: Some(Special::RollsAtRoundEnd),
			..OrderRole::mult(Main, Mul)
		},
		J::Vampire => OrderRole {
			special: Some(Special::EditsPlayed),
			..OrderRole::mult(Main, Mul)
		},
		J::Madness => OrderRole {
			at_blind: Some(BlindAct::Acts),
			..OrderRole::mult(Main, Mul)
		},
		J::MidasMask | J::Dna => OrderRole::special(Special::EditsPlayed),
		J::Matador => OrderRole {
			money: Some(Money::Pays),
			..OrderRole::NONE
		},
		J::Bull => OrderRole {
			money: Some(Money::Reads),
			..OrderRole::NONE
		},
		J::Vagabond => OrderRole {
			special: Some(Special::CreatesConsumable),
			money: Some(Money::Reads),
			..OrderRole::NONE
		},
		J::J8Ball | J::Superposition | J::Seance | J::SixthSense => {
			OrderRole::special(Special::CreatesConsumable)
		}
		J::Chicot => OrderRole {
			at_blind: Some(BlindAct::Acts),
			..OrderRole::NONE
		},
		J::Burglar | J::RiffRaff | J::Cartomancer | J::Marble => OrderRole {
			at_blind: Some(BlindAct::ActsWhenCopied),
			..OrderRole::NONE
		},
		J::Sly
		| J::Wily
		| J::Clever
		| J::Devious
		| J::Crafty
		| J::Banner
		| J::Stuntman
		| J::BlueJoker
		| J::Wee
		| J::Square
		| J::Runner
		| J::IceCream
		| J::Castle
		| J::Stone
		| J::Hiker
		| J::ScaryFace
		| J::OddTodd
		| J::Arrowhead
		| J::Ticket
		| J::Business
		| J::RoughGem
		| J::ReservedParking
		| J::TodoList
		| J::Space
		| J::SockAndBuskin
		| J::HangingChad
		| J::Dusk
		| J::Selzer
		| J::Hack
		| J::Mime
		| J::FourFingers
		| J::CreditCard
		| J::Chaos
		| J::DelayedGrat
		| J::Pareidolia
		| J::Egg
		| J::Splash
		| J::Faceless
		| J::Shortcut
		| J::Cloud9
		| J::Rocket
		| J::Luchador
		| J::Gift
		| J::TurtleBean
		| J::Mail
		| J::ToTheMoon
		| J::Hallucination
		| J::Juggler
		| J::Drunkard
		| J::Golden
		| J::DietCola
		| J::Trading
		| J::MrBones
		| J::Troubadour
		| J::Certificate
		| J::Smeared
		| J::RingMaster
		| J::MerryAndy
		| J::Invisible
		| J::Satellite
		| J::Astronomer
		| J::Burnt
		| J::Perkeo => OrderRole::NONE,
	}
}
