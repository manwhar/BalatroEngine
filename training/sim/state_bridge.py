"""Bidirectional bridge between Python `GameState` trajectories and `antezero_sim`.

Converts scraped `GameState` snapshots into canonical Balatro JSON state dumps accepted by
`antezero_sim.Game.from_dump` / `StartPool.add_state_json`, hydrates shop/pack CV observations
attached to action metadata, maps player `Action` objects to `antezero_sim`'s 152-action +
5-card pointer space, and computes exact packed `pick_masks` for supervised Behavior Cloning.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

import antezero_sim
import numpy as np
import torch

from game.balatro_models import (
    Action,
    ActionType,
    BlindName,
    BoosterPack,
    BoosterSize,
    BoosterType,
    Deck,
    Edition,
    Enhancement,
    HandCard,
    Joker,
    JokerName,
    Location,
    Planet,
    PlanetName,
    PlayingCard,
    PokerHand,
    Rank,
    Seal,
    SkipTag,
    Spectral,
    SpectralName,
    Stake,
    Suit,
    Tarot,
    TarotName,
    Voucher,
    VoucherName,
)
from game.engine.poker_hands import evaluate_poker_hand
from game.gamestate import GameState

from ..models import hand_select as HS
from .env import ACTION_INDEX, ACTIONS, BalatroEnv, HANDS

# Canonical Deck -> antezero back key
DECK_TO_KEY: dict[Deck, str] = {
    Deck.RED_DECK: "b_red",
    Deck.BLUE_DECK: "b_blue",
    Deck.YELLOW_DECK: "b_yellow",
    Deck.GREEN_DECK: "b_green",
    Deck.BLACK_DECK: "b_black",
    Deck.MAGIC_DECK: "b_magic",
    Deck.NEBULA_DECK: "b_nebula",
    Deck.GHOST_DECK: "b_ghost",
    Deck.ABANDONED_DECK: "b_abandoned",
    Deck.CHECKERED_DECK: "b_checkered",
    Deck.ZODIAC_DECK: "b_zodiac",
    Deck.PAINTED_DECK: "b_painted",
    Deck.ANAGLYPH_DECK: "b_anaglyph",
    Deck.PLASMA_DECK: "b_plasma",
    Deck.ERRATIC_DECK: "b_erratic",
}

STAKE_TO_INT: dict[Stake, int] = {
    Stake.WHITE: 1,
    Stake.RED: 2,
    Stake.GREEN: 3,
    Stake.BLACK: 4,
    Stake.BLUE: 5,
    Stake.PURPLE: 6,
    Stake.ORANGE: 7,
    Stake.GOLD: 8,
}

ENHANCEMENT_TO_KEY: dict[Enhancement, str] = {
    Enhancement.NONE: "c_base",
    Enhancement.BONUS: "m_bonus",
    Enhancement.MULT: "m_mult",
    Enhancement.WILD: "m_wild",
    Enhancement.GLASS: "m_glass",
    Enhancement.STEEL: "m_steel",
    Enhancement.STONE: "m_stone",
    Enhancement.GOLD: "m_gold",
    Enhancement.LUCKY: "m_lucky",
}

EDITION_TO_SIM: dict[Edition, str | None] = {
    Edition.NONE: None,
    Edition.FOIL: "foil",
    Edition.HOLOGRAPHIC: "holo",
    Edition.POLYCHROME: "polychrome",
    Edition.NEGATIVE: "negative",
}

SEAL_TO_SIM: dict[Seal, str | None] = {
    Seal.NONE: None,
    Seal.GOLD: "Gold",
    Seal.RED: "Red",
    Seal.BLUE: "Blue",
    Seal.PURPLE: "Purple",
}

RANK_TO_ID: dict[Rank, int] = {
    Rank.TWO: 2,
    Rank.THREE: 3,
    Rank.FOUR: 4,
    Rank.FIVE: 5,
    Rank.SIX: 6,
    Rank.SEVEN: 7,
    Rank.EIGHT: 8,
    Rank.NINE: 9,
    Rank.TEN: 10,
    Rank.JACK: 11,
    Rank.QUEEN: 12,
    Rank.KING: 13,
    Rank.ACE: 14,
}

RANK_TO_CARD_CODE: dict[Rank, str] = {
    **{Rank(str(n)): str(n) for n in range(2, 10)},
    Rank.TEN: "T",
    Rank.JACK: "J",
    Rank.QUEEN: "Q",
    Rank.KING: "K",
    Rank.ACE: "A",
}

SUIT_TO_SIM: dict[Suit, tuple[str, str, float]] = {
    Suit.SPADES: ("Spades", "S", 0.004),
    Suit.HEARTS: ("Hearts", "H", 0.003),
    Suit.CLUBS: ("Clubs", "C", 0.002),
    Suit.DIAMONDS: ("Diamonds", "D", 0.001),
}

PACK_STATE_BY_TYPE: dict[BoosterType, str] = {
    BoosterType.ARCANA: "TAROT_PACK",
    BoosterType.CELESTIAL: "PLANET_PACK",
    BoosterType.SPECTRAL: "SPECTRAL_PACK",
    BoosterType.STANDARD: "STANDARD_PACK",
    BoosterType.BUFFOON: "BUFFOON_PACK",
}

# Exact antezero blind keys matching sim/src/data_gen.rs
BLIND_NAME_TO_KEY: dict[BlindName, str] = {
    BlindName.SMALL: "bl_small",
    BlindName.BIG: "bl_big",
    BlindName.THE_ARM: "bl_arm",
    BlindName.THE_CLUB: "bl_club",
    BlindName.THE_EYE: "bl_eye",
    BlindName.AMBER_ACORN: "bl_final_acorn",
    BlindName.CERULEAN_BELL: "bl_final_bell",
    BlindName.CRIMSON_HEART: "bl_final_heart",
    BlindName.VERDANT_LEAF: "bl_final_leaf",
    BlindName.VIOLET_VESSEL: "bl_final_vessel",
    BlindName.THE_FISH: "bl_fish",
    BlindName.THE_FLINT: "bl_flint",
    BlindName.THE_GOAD: "bl_goad",
    BlindName.THE_HEAD: "bl_head",
    BlindName.THE_HOOK: "bl_hook",
    BlindName.THE_HOUSE: "bl_house",
    BlindName.THE_MANACLE: "bl_manacle",
    BlindName.THE_MARK: "bl_mark",
    BlindName.THE_MOUTH: "bl_mouth",
    BlindName.THE_NEEDLE: "bl_needle",
    BlindName.THE_OX: "bl_ox",
    BlindName.THE_PILLAR: "bl_pillar",
    BlindName.THE_PLANT: "bl_plant",
    BlindName.THE_PSYCHIC: "bl_psychic",
    BlindName.THE_SERPENT: "bl_serpent",
    BlindName.THE_TOOTH: "bl_tooth",
    BlindName.THE_WALL: "bl_wall",
    BlindName.THE_WATER: "bl_water",
    BlindName.THE_WHEEL: "bl_wheel",
    BlindName.THE_WINDOW: "bl_window",
}

TAG_NAME_TO_KEY: dict[str, str] = {
    "Uncommon Tag": "tag_uncommon",
    "Rare Tag": "tag_rare",
    "Negative Tag": "tag_negative",
    "Foil Tag": "tag_foil",
    "Holographic Tag": "tag_holo",
    "Polychrome Tag": "tag_polychrome",
    "Investment Tag": "tag_investment",
    "Voucher Tag": "tag_voucher",
    "Boss Tag": "tag_boss",
    "Standard Tag": "tag_standard",
    "Charm Tag": "tag_charm",
    "Meteor Tag": "tag_meteor",
    "Buffoon Tag": "tag_buffoon",
    "Handy Tag": "tag_handy",
    "Garbage Tag": "tag_garbage",
    "Ethereal Tag": "tag_ethereal",
    "Coupon Tag": "tag_coupon",
    "Double Tag": "tag_double",
    "Juggle Tag": "tag_juggle",
    "D6 Tag": "tag_d_six",
    "Top-up Tag": "tag_top_up",
    "Speed Tag": "tag_skip",
    "Skip Tag": "tag_skip",
    "Orbital Tag": "tag_orbital",
    "Economy Tag": "tag_economy",
}


def _build_center_maps():
    rs_path = Path(__file__).resolve().parents[1] / "reinforcement" / "antezero_sim_rs" / "sim" / "src" / "data_gen.rs"
    jokers: dict[str, str] = {}
    tarots: dict[str, str] = {}
    planets: dict[str, str] = {}
    spectrals: dict[str, str] = {}
    vouchers: dict[str, str] = {}

    if rs_path.exists():
        rs_text = rs_path.read_text(encoding="utf-8")
        targets = (
            ("JOKER_DEFS", jokers),
            ("TAROT_DEFS", tarots),
            ("PLANET_DEFS", planets),
            ("SPECTRAL_DEFS", spectrals),
            ("VOUCHER_DEFS", vouchers),
        )
        for const_name, dst in targets:
            idx = rs_text.find(f"pub const {const_name}:")
            if idx < 0:
                continue
            chunk = rs_text[idx : idx + 120_000]
            end = chunk.find("];")
            for key, name in re.findall(r'key:\s*"([^"]+)",\s*name:\s*"([^"]+)"', chunk[:end]):
                dst[name] = key

    # Handle spelling differences between balatro_models.py and Balatro/AnteZero Lua keys
    jokers.update(
        {
            "Séance": "j_seance",
            "Seance": "j_seance",
            "Riff-Raff": "j_riff_raff",
            "Riff-raff": "j_riff_raff",
            "Driver's License": "j_drivers_license",
            "Driver": "j_drivers_license",
            "Canio": "j_caino",
            "Caino": "j_caino",
        }
    )
    cons = {**tarots, **planets, **spectrals}

    # Verify all centers exist in compiled antezero_sim and cover all Python enums
    valid_keys = {k for k, _, _ in antezero_sim.centers()}
    for d in (jokers, cons, vouchers):
        for k in d.values():
            if k not in valid_keys:
                raise RuntimeError(f"Center key {k!r} missing from antezero_sim.centers()")
    for enum_cls, mapping in (
        (JokerName, jokers),
        (TarotName, tarots),
        (PlanetName, planets),
        (SpectralName, spectrals),
        (VoucherName, vouchers),
    ):
        missing = [m.value for m in enum_cls if m.value not in mapping]
        if missing:
            raise RuntimeError(f"Unmapped {enum_cls.__name__} entries in state_bridge: {missing}")

    return jokers, tarots, planets, spectrals, cons, vouchers


JOKER_NAME_TO_KEY, TAROT_NAME_TO_KEY, PLANET_NAME_TO_KEY, SPECTRAL_NAME_TO_KEY, CONS_NAME_TO_KEY, VOUCHER_NAME_TO_KEY = (
    _build_center_maps()
)


def booster_to_key(pack: BoosterPack) -> str:
    btype = pack.booster_type.value.lower()
    bsize = pack.size.value.lower()
    if bsize == "regular":
        bsize = "normal"
    return f"p_{btype}_{bsize}_1"


_VOUCHER_REQUIRES: dict[VoucherName, VoucherName] = {
    VoucherName.OVERSTOCK_PLUS: VoucherName.OVERSTOCK,
    VoucherName.LIQUIDATION: VoucherName.CLEARANCE_SALE,
    VoucherName.GLOW_UP: VoucherName.HONE,
    VoucherName.REROLL_GLUT: VoucherName.REROLL_SURPLUS,
    VoucherName.OMEN_GLOBE: VoucherName.CRYSTAL_BALL,
    VoucherName.OBSERVATORY: VoucherName.TELESCOPE,
    VoucherName.NACHO_TONG: VoucherName.GRABBER,
    VoucherName.RECYCLOMANCY: VoucherName.WASTEFUL,
    VoucherName.TAROT_TYCOON: VoucherName.TAROT_MERCHANT,
    VoucherName.PLANET_TYCOON: VoucherName.PLANET_MERCHANT,
    VoucherName.MONEY_TREE: VoucherName.SEED_MONEY,
    VoucherName.ANTIMATTER: VoucherName.BLANK,
    VoucherName.ILLUSION: VoucherName.MAGIC_TRICK,
    VoucherName.PALETTE: VoucherName.PAINT_BRUSH,
    VoucherName.RETCON: VoucherName.DIRECTORS_CUT,
    VoucherName.PETROGLYPH: VoucherName.HIEROGLYPH,
}

_ACT_PLAY = ACTION_INDEX["PLAY"]
_ACT_DISCARD = ACTION_INDEX["DISCARD"]
_ACT_SELECT_BLIND = ACTION_INDEX["SELECT_BLIND"]
_ACT_SKIP_BLIND = ACTION_INDEX["SKIP_BLIND"]
_ACT_REROLL_BOSS = ACTION_INDEX["REROLL_BOSS"]
_ACT_CASH_OUT = ACTION_INDEX["CASH_OUT"]
_ACT_END_SHOP = ACTION_INDEX["END_SHOP"]
_ACT_REROLL = ACTION_INDEX["REROLL"]
_ACT_BUY = ACTION_INDEX["BUY_0"]
_ACT_BUY_USE = ACTION_INDEX["BUY_USE_0"]
_ACT_REDEEM = ACTION_INDEX["REDEEM_0"]
_ACT_OPEN = ACTION_INDEX["OPEN_0"]
_ACT_PICK = ACTION_INDEX["PICK_0"]
_ACT_SKIP_PACK = ACTION_INDEX["SKIP_PACK"]
_ACT_SELL_JOKER = ACTION_INDEX["SELL_JOKER_0"]
_ACT_SELL_CONS = ACTION_INDEX["SELL_CONS_0"]
_ACT_USE_CONS = ACTION_INDEX["USE_CONS_0"]
_ACT_REORDER_JOKERS = ACTION_INDEX["REORDER_JOKERS"]
_ACT_PLAY_HAND = ACTION_INDEX["PLAY_" + HANDS[0].upper().replace(" ", "_")]


class _BridgeCache:
    """Caches baseline run dumps and center card JSON templates to avoid repeated Rust init."""

    def __init__(self) -> None:
        self._base_dumps: dict[tuple[str, int], dict[str, Any]] = {}
        self._playing_tpl: dict[str, Any] | None = None
        self._joker_tpls: dict[str, dict[str, Any]] = {}
        self._cons_tpls: dict[str, dict[str, Any]] = {}
        self._centers_info: dict[str, tuple[str, str]] = {k: (n, s) for k, n, s in antezero_sim.centers()}

        all_centers = [k for k, _, _ in antezero_sim.centers()]
        self._joker_list = [k for k in all_centers if k.startswith("j_")]
        cons_list = [k for k in all_centers if k.startswith("c_")]
        p_idx = cons_list.index("c_mercury")
        s_idx = cons_list.index("c_familiar")
        self._tarots = cons_list[:p_idx]
        self._planets = cons_list[p_idx:s_idx]
        self._spectrals = cons_list[s_idx:]

    def base_dump(self, deck_key: str, stake_int: int) -> dict[str, Any]:
        key = (deck_key, stake_int)
        tpl = self._base_dumps.get(key)
        if tpl is None:
            g = antezero_sim.Game("BRIDGESE", deck_key, stake_int)
            tpl = json.loads(g.state_json())
            self._base_dumps[key] = tpl
        return copy.deepcopy(tpl)

    def playing_template(self) -> dict[str, Any]:
        if self._playing_tpl is None:
            g = antezero_sim.Game("BRIDGESE")
            dump = json.loads(g.state_json())
            self._playing_tpl = copy.deepcopy(dump["deck"][0])
        return copy.deepcopy(self._playing_tpl)

    def card_template(self, key: str) -> dict[str, Any]:
        if key in self._joker_tpls:
            return copy.deepcopy(self._joker_tpls[key])
        if key in self._cons_tpls:
            return copy.deepcopy(self._cons_tpls[key])

        g = antezero_sim.Game("BRIDGESE")
        if key.startswith("j_"):
            idx = self._joker_list.index(key)
            g.inject(f"inject_joker {idx} 0 0")
            tpl = json.loads(g.state_json())["jokers"][-1]
            self._joker_tpls[key] = tpl
            return copy.deepcopy(tpl)

        for set_id, lst in enumerate((self._tarots, self._planets, self._spectrals)):
            if key in lst:
                g.inject(f"inject_cons {set_id} {lst.index(key)} 0")
                tpl = json.loads(g.state_json())["consumables"][-1]
                self._cons_tpls[key] = tpl
                return copy.deepcopy(tpl)

        # Vouchers / boosters use minimal generic core template
        cset = "Voucher" if key.startswith("v_") else "Booster"
        tpl = {
            "key": key,
            "sort_id": 1,
            "edition": None,
            "debuff": False,
            "facing": "front",
            "base_cost": 10 if cset == "Voucher" else 4,
            "extra_cost": 0,
            "cost": 10 if cset == "Voucher" else 4,
            "sell_cost": 5 if cset == "Voucher" else 2,
            "added_to_deck": False,
            "ability": {
                "set": cset,
                "couponed": False,
                "hands_played_at_create": 0,
                "queue_negative_removal": False,
            },
        }
        if cset == "Booster":
            tpl["ability"]["booster_pos"] = 1
        return tpl


_CACHE: _BridgeCache | None = None


def get_cache() -> _BridgeCache:
    global _CACHE
    if _CACHE is None:
        _CACHE = _BridgeCache()
    return _CACHE


def _parse_booster_from_meta(d: dict[str, Any]) -> BoosterPack:
    btype_raw = str(d.get("booster_type", "Arcana"))
    bsize_raw = str(d.get("size", "Regular"))
    btype = BoosterType(btype_raw) if btype_raw in {x.value for x in BoosterType} else BoosterType.ARCANA
    bsize = BoosterSize(bsize_raw) if bsize_raw in {x.value for x in BoosterSize} else BoosterSize.REGULAR
    default_extra = 2 if btype == BoosterType.BUFFOON and bsize == BoosterSize.REGULAR else (
        4 if btype == BoosterType.BUFFOON and bsize == BoosterSize.JUMBO else (
            5 if bsize != BoosterSize.REGULAR else 3
        )
    )
    default_choose = 2 if bsize == BoosterSize.MEGA else 1
    default_cost = {BoosterSize.REGULAR: 4, BoosterSize.JUMBO: 6, BoosterSize.MEGA: 8}[bsize]
    return BoosterPack(
        booster_type=btype,
        size=bsize,
        cost=int(d.get("cost", default_cost)),
        choose=int(d.get("choose", default_choose)),
        extra=int(d.get("extra", default_extra)),
        couponed=bool(d.get("couponed", False)),
    )


def _card_from_observed(d: dict[str, Any]):
    ctype = str(d.get("type", "")).lower()
    ed_raw = str(d.get("edition") or "none").lower()
    ed = Edition(ed_raw) if ed_raw in {e.value for e in Edition} else Edition.NONE
    rental = bool(d.get("rental", False))
    if ctype == "joker":
        name_str = str(d.get("name", ""))
        j_name = JokerName(name_str)
        st_dict = dict(d.get("state") or {})
        return Joker(
            name=j_name,
            edition=ed,
            eternal=bool(d.get("eternal", False)),
            perishable=bool(d.get("perishable", False)),
            perish_tally=int(d.get("perish_tally", 5)),
            rental=rental,
            state=st_dict,
        )
    if ctype == "tarot":
        return Tarot(name=TarotName(str(d["name"])), edition=ed, rental=rental)
    if ctype == "planet":
        return Planet(name=PlanetName(str(d["name"])), edition=ed, rental=rental)
    if ctype == "spectral":
        return Spectral(name=SpectralName(str(d["name"])), edition=ed, rental=rental)
    if ctype == "playing_card":
        r_raw = str(d.get("rank", "Ace"))
        s_raw = str(d.get("suit", "spades")).lower()
        enh_raw = str(d.get("enhancement") or "none").lower()
        seal_raw = str(d.get("seal") or "none").lower()
        rank = Rank(r_raw) if r_raw in {r.value for r in Rank} else Rank.ACE
        suit = Suit(s_raw) if s_raw in {s.value for s in Suit} else Suit.SPADES
        enh = Enhancement(enh_raw) if enh_raw in {e.value for e in Enhancement} else Enhancement.NONE
        seal = Seal(seal_raw) if seal_raw in {s.value for s in Seal} else Seal.NONE
        return PlayingCard(rank=rank, suit=suit, enhancement=enh, edition=ed, seal=seal, rental=rental)
    raise ValueError(f"Unknown observed card type: {d}")


_SUIT_SORT_ORDER: dict[Suit, int] = {
    Suit.SPADES: 4,
    Suit.HEARTS: 3,
    Suit.CLUBS: 2,
    Suit.DIAMONDS: 1,
    Suit.NONE: 0,
}


def _balatro_hand_sort_key(hc: HandCard) -> tuple[int, int, int, int, str, str, str]:
    """Canonical Balatro `HandSort::Rank` (`desc`) comparator matching `sim/src/card/playing_card.rs`.

    Crucially depends ONLY on card-intrinsic attributes (never on `hc.selected` or append order),
    preventing any positional data leakage when reconstructing pre-decision hands from
    `post_state.hand.cards + action.selected_cards`.
    """
    c = hc.card
    is_stone = c.enhancement == Enhancement.STONE
    rank_id = -1 if is_stone else RANK_TO_ID.get(c.rank, 0)
    suit_ord = -1 if is_stone else _SUIT_SORT_ORDER.get(c.suit, 0)
    return (
        0 if is_stone else 1,
        rank_id,
        suit_ord,
        int(c.id or 0),
        c.enhancement.value,
        c.edition.value,
        c.seal.value,
    )


def _parse_target_card(raw: Any):
    """Normalizes `action.metadata['target_card']` (model object or serialized dict) into a card object."""
    if raw is None or isinstance(raw, (Joker, Tarot, Planet, Spectral, PlayingCard, Voucher, BoosterPack)):
        return raw
    if isinstance(raw, dict):
        ctype = str(raw.get("type", "")).lower()
        if ctype == "voucher" and raw.get("name"):
            return Voucher(name=VoucherName(str(raw["name"])))
        if ctype == "booster_pack" or "booster_type" in raw:
            return _parse_booster_from_meta(raw)
        if ctype in ("joker", "tarot", "planet", "spectral", "playing_card"):
            return _card_from_observed(raw)
    return None


def hydrate_state_with_action_obs(
    state: GameState,
    action: Action | None,
    *,
    post_state: GameState | None = None,
) -> GameState:
    """Returns a shallow copy of `state` hydrated with CV shop/pack shelves and pre-decision hand."""
    meta = (action.metadata or {}) if action is not None else {}
    obs_shop = meta.get("observed_shop") or {}
    need_shop_cards = state.location == Location.SHOP and bool(obs_shop.get("cards"))
    need_shop_vouchers = state.location == Location.SHOP and bool(obs_shop.get("vouchers"))
    need_shop_packs = state.location == Location.SHOP and bool(obs_shop.get("packs"))
    need_post_shop_fallback = (
        state.location == Location.SHOP
        and post_state is not None
        and action is not None
        and action.type
        in (
            ActionType.BUY_CARD,
            ActionType.BUY_AND_USE,
            ActionType.OPEN_PACK,
            ActionType.REDEEM_VOUCHER,
            ActionType.USE_CONSUMABLE,
            ActionType.SELL_CARD,
            ActionType.NEXT_ROUND,
        )
        and (
            (
                not need_shop_cards
                and not state.shop_cards
                and (bool(post_state.shop_cards) or action.type in (ActionType.BUY_CARD, ActionType.BUY_AND_USE))
            )
            or (
                not need_shop_vouchers
                and not state.shop_vouchers
                and (bool(post_state.shop_vouchers) or action.type == ActionType.REDEEM_VOUCHER)
            )
            or (
                not need_shop_packs
                and not state.shop_packs
                and (bool(post_state.shop_packs) or action.type == ActionType.OPEN_PACK)
            )
        )
    )
    need_pack = (
        state.location == Location.PACK
        and bool(meta.get("observed_pack"))
    )
    need_hand = (
        action is not None
        and post_state is not None
        and action.type in (ActionType.PLAY_HAND, ActionType.DISCARD, ActionType.USE_CONSUMABLE, ActionType.USE_IN_PACK)
        and bool(post_state.hand.cards)
    )
    if not (need_shop_cards or need_shop_vouchers or need_shop_packs or need_post_shop_fallback or need_pack or need_hand):
        return state

    st = copy.copy(state)
    if need_shop_cards:
        st.shop_cards = [_card_from_observed(c) for c in obs_shop["cards"]]
    if need_shop_vouchers:
        st.shop_vouchers = [Voucher(name=VoucherName(str(v["name"]))) for v in obs_shop["vouchers"] if v.get("name")]
    if need_shop_packs:
        st.shop_packs = [_parse_booster_from_meta(p) for p in obs_shop["packs"]]
    if need_post_shop_fallback and post_state is not None and action is not None:
        # On the first shop action after Cash Out, `post_processing` often records the
        # remaining shelf onto `post_state` without attaching `observed_shop` to the pre-state.
        # Reconstruct the pre-action shelf by restoring `target_card` at `target_idx`.
        tc = _parse_target_card(meta.get("target_card"))
        tgt = int(action.target_idx) if action.target_idx is not None and action.target_idx >= 0 else 0
        if not need_shop_cards and not st.shop_cards:
            cards = list(post_state.shop_cards)
            if action.type in (ActionType.BUY_CARD, ActionType.BUY_AND_USE) and isinstance(
                tc, (Joker, Tarot, Planet, Spectral, PlayingCard)
            ):
                cards.insert(min(tgt, len(cards)), tc)
            st.shop_cards = cards
        if not need_shop_vouchers and not st.shop_vouchers:
            vouchers = list(post_state.shop_vouchers)
            if action.type == ActionType.REDEEM_VOUCHER and isinstance(tc, Voucher):
                vouchers.insert(min(tgt, len(vouchers)), tc)
            st.shop_vouchers = vouchers
        if not need_shop_packs and not st.shop_packs:
            packs = list(post_state.shop_packs)
            if action.type == ActionType.OPEN_PACK and isinstance(tc, BoosterPack):
                packs.insert(min(tgt, len(packs)), tc)
            st.shop_packs = packs
    if need_pack:
        st.pack_cards = [_card_from_observed(c) for c in meta["observed_pack"]]
        if st.active_pack is None and st.pack_cards:
            first = st.pack_cards[0]
            if isinstance(first, Tarot):
                bt = BoosterType.ARCANA
            elif isinstance(first, Planet):
                bt = BoosterType.CELESTIAL
            elif isinstance(first, Spectral):
                bt = BoosterType.SPECTRAL
            elif isinstance(first, PlayingCard):
                bt = BoosterType.STANDARD
            else:
                bt = BoosterType.BUFFOON
            st.active_pack = BoosterPack(
                booster_type=bt,
                size=BoosterSize.REGULAR,
                cost=4,
                choose=1,
                extra=len(st.pack_cards),
            )
    if need_hand and post_state is not None and action is not None:
        # `post_processing` observes the pre-decision hand on `action.target_frame` and stores the
        # post-action hand diff onto `post_state`. Reconstruct the pre-decision hand by restoring
        # modified/removed `selected_cards` back into `post_state.hand.cards`, then sort in
        # canonical Balatro `HandSort::Rank` (`desc`) order so removed cards are NEVER leaked at
        # the rightmost hand indices.
        reconstructed = [copy.copy(hc) for hc in post_state.hand.cards]
        id_to_idx = {hc.card.id: idx for idx, hc in enumerate(reconstructed) if hc.card.id}
        appended = False
        for sel in action.selected_cards:
            if sel.id and sel.id in id_to_idx:
                reconstructed[id_to_idx[sel.id]] = HandCard(card=copy.copy(sel), selected=False)
            else:
                reconstructed.append(HandCard(card=copy.copy(sel), selected=False))
                appended = True
        tc = _parse_target_card(meta.get("target_card"))
        is_in_place_death = (not appended) and getattr(tc, "name", None) == TarotName.DEATH
        if not is_in_place_death:
            reconstructed.sort(key=_balatro_hand_sort_key, reverse=True)
        st.hand = copy.copy(state.hand)
        st.hand.cards = reconstructed
    return st


def _serialize_playing_card_dump(
    cache: _BridgeCache,
    card: PlayingCard,
    *,
    sort_id: int,
    facing_back: bool = False,
    forced_rank_slot: int | None = None,
    in_hand: bool = False,
    in_discard: bool = False,
    played_this_ante: bool = False,
) -> dict[str, Any]:
    out = cache.playing_template()
    rank = card.rank if card.rank != Rank.NONE else Rank.ACE
    suit = card.suit if card.suit != Suit.NONE else Suit.SPADES
    suit_name, suit_ch, suit_orig = SUIT_TO_SIM[suit]
    rank_id = RANK_TO_ID[rank]
    rank_code = RANK_TO_CARD_CODE[rank]
    enh_key = ENHANCEMENT_TO_KEY.get(card.enhancement, "c_base")

    out["sort_id"] = sort_id
    out["key"] = enh_key
    out["card"] = f"{suit_ch}_{rank_code}"
    out["rank"] = rank_id
    out["suit"] = suit_name
    out["suit_nominal_original"] = suit_orig
    out["edition"] = EDITION_TO_SIM.get(card.edition)
    out["seal"] = SEAL_TO_SIM.get(card.seal)
    out["debuff"] = bool(card.debuffed)
    out["facing"] = "back" if facing_back else "front"
    out["perma_bonus"] = int(card.bonus_chips)
    out["times_played"] = int(getattr(card, "times_played", 0) or 0)
    out["highlighted"] = forced_rank_slot if forced_rank_slot is not None else False
    ab = out["ability"]
    ab["set"] = "Default" if enh_key == "c_base" else "Enhanced"
    ab["perma_bonus"] = int(card.bonus_chips)
    ab["forced_selection"] = bool(forced_rank_slot is not None)
    ab["played_this_ante"] = bool(played_this_ante)
    ab["couponed"] = bool(card.couponed)
    return out


def _serialize_item_dump(
    cache: _BridgeCache,
    card: Any,
    *,
    sort_id: int,
    state: GameState,
    booster_pos: int | None = None,
    added_to_deck: bool = True,
) -> dict[str, Any]:
    if isinstance(card, PlayingCard):
        return _serialize_playing_card_dump(cache, card, sort_id=sort_id, facing_back=False)

    discount = state.discount_percent
    inflation = state.inflation
    astro = any(j.name == JokerName.ASTRONOMER and not j.debuffed for j in state.inventory.jokers)

    if isinstance(card, Joker):
        key = JOKER_NAME_TO_KEY[card.name.value]
        out = cache.card_template(key)
        out["sort_id"] = sort_id
        out["edition"] = EDITION_TO_SIM.get(card.edition)
        out["debuff"] = bool(card.debuffed)
        out["facing"] = "back" if card.facing_back else "front"
        out["cost"] = card.get_cost(discount_percent=discount, inflation=inflation, astronomer=astro)
        out["sell_cost"] = card.get_sell_value(discount_percent=discount, inflation=inflation, astronomer=astro)
        out["added_to_deck"] = added_to_deck
        ab = out["ability"]
        ab["couponed"] = bool(card.couponed)
        ab["eternal"] = bool(card.eternal)
        ab["rental"] = bool(card.rental)
        ab["extra_value"] = int(card.extra_value)
        if card.perishable:
            ab["perishable"] = True
            ab["perish_tally"] = int(card.perish_tally)
        js = card.state or {}
        if "mult" in js:
            ab["mult"] = float(js["mult"])
        if "x_mult" in js:
            if key == "j_caino" and "caino_xmult" in ab:
                ab["caino_xmult"] = float(js["x_mult"])
            else:
                ab["x_mult"] = float(js["x_mult"])
        if "caino_xmult" in js and "caino_xmult" in ab:
            ab["caino_xmult"] = float(js["caino_xmult"])
        if isinstance(ab.get("extra"), dict):
            if "chips" in js and "chips" in ab["extra"]:
                ab["extra"]["chips"] = float(js["chips"])
            if "payout" in js and "dollars" in ab["extra"]:
                ab["extra"]["dollars"] = float(js["payout"])
            if "h_size" in js and "h_size" in ab["extra"]:
                ab["extra"]["h_size"] = float(js["h_size"])
        elif key == "j_selzer" and "hands_left" in js:
            ab["extra"] = float(js["hands_left"])
        if "rounds" in js and "invis_rounds" in ab:
            ab["invis_rounds"] = float(js["rounds"])
        if "discards" in js and "yorick_discards" in ab:
            ab["yorick_discards"] = float(js["discards"])
        if "remaining" in js and "loyalty_remaining" in ab:
            ab["loyalty_remaining"] = float(js["remaining"])
        if "target_hand" in js and "to_do_poker_hand" in ab:
            ab["to_do_poker_hand"] = str(js["target_hand"])
        if "driver_tally" in js and "driver_tally" in ab:
            ab["driver_tally"] = float(js["driver_tally"])
        if "nine_tally" in js and "nine_tally" in ab:
            ab["nine_tally"] = float(js["nine_tally"])
        return out

    if isinstance(card, (Tarot, Planet, Spectral)):
        key = CONS_NAME_TO_KEY[card.name.value]
        out = cache.card_template(key)
        out["sort_id"] = sort_id
        out["edition"] = EDITION_TO_SIM.get(card.edition)
        out["cost"] = card.get_cost(discount_percent=discount, inflation=inflation, astronomer=astro)
        out["sell_cost"] = card.get_sell_value(discount_percent=discount, inflation=inflation, astronomer=astro)
        out["added_to_deck"] = added_to_deck
        out["ability"]["couponed"] = bool(card.couponed)
        out["ability"]["extra_value"] = int(card.extra_value)
        return out

    if isinstance(card, Voucher):
        key = VOUCHER_NAME_TO_KEY[card.name.value]
        out = cache.card_template(key)
        out["sort_id"] = sort_id
        out["cost"] = card.get_cost(discount_percent=discount, inflation=inflation)
        out["sell_cost"] = max(1, out["cost"] // 2)
        return out

    if isinstance(card, BoosterPack):
        key = booster_to_key(card)
        out = cache.card_template(key)
        out["sort_id"] = sort_id
        out["cost"] = card.get_cost(discount_percent=discount, inflation=inflation, astronomer=astro)
        out["sell_cost"] = max(1, out["cost"] // 2)
        out["ability"]["couponed"] = bool(card.couponed)
        if booster_pos is not None:
            out["ability"]["booster_pos"] = booster_pos + 1
        return out

    raise TypeError(f"Unsupported card type for state dump: {type(card)}")


def _estimate_round_dollars(state: GameState) -> float:
    """Computes expected Cash Out payout in `ROUND_EVAL`, matching `sim/src/round/end.rs`."""
    cur_blind = state.current_blind
    stake_int = STAKE_TO_INT.get(state.stake, 1)
    if cur_blind == BlindName.SMALL:
        dollars = 0.0 if stake_int >= 2 else 3.0
    elif cur_blind == BlindName.BIG:
        dollars = 4.0
    else:
        dollars = 5.0

    hands_left = max(0, int(state.hands_left if state.hands_left is not None else 0))
    discards_left = max(0, int(state.discards_left if state.discards_left is not None else 0))
    if state.deck == Deck.GREEN_DECK:
        dollars += float(hands_left * 2 + discards_left)
    else:
        dollars += float(hands_left)

    for j in state.inventory.jokers:
        if j.debuffed:
            continue
        if j.name == JokerName.GOLDEN_JOKER:
            dollars += 4.0
        elif j.name == JokerName.CLOUD_9:
            nines = sum(1 for c in (state.full_deck or []) if c.rank == Rank.NINE)
            dollars += float(nines)
        elif j.name == JokerName.ROCKET:
            dollars += float((j.state or {}).get("payout", 1))
        elif j.name == JokerName.SATELLITE:
            dollars += float(len(state.unique_planets_used))
        elif j.name == JokerName.DELAYED_GRATIFICATION and state.discards_used_this_round == 0:
            dollars += float(discards_left * 2)

    if cur_blind not in (BlindName.SMALL, BlindName.BIG):
        inv_tags = sum(1 for t in state.active_tags if t == SkipTag.INVESTMENT_TAG)
        dollars += float(25 * inv_tags)

    money = float(state.money if state.money is not None else 0)
    if money >= 5.0 and not state.no_interest and state.deck != Deck.GREEN_DECK:
        cap = 100.0 if VoucherName.MONEY_TREE in state.vouchers_redeemed else (
            50.0 if VoucherName.SEED_MONEY in state.vouchers_redeemed else 25.0
        )
        per_five = 1.0 + sum(1 for j in state.inventory.jokers if j.name == JokerName.TO_THE_MOON and not j.debuffed)
        dollars += per_five * min(int(money // 5), int(cap // 5))
    return float(max(0.0, dollars))


def build_state_dump(state: GameState, *, bosses_used: dict[str, int] | None = None) -> dict[str, Any]:
    """Converts a Python `GameState` into a valid `antezero_sim.Game.from_dump` JSON dict."""
    cache = get_cache()
    deck_key = DECK_TO_KEY.get(state.deck, "b_red")
    stake_int = STAKE_TO_INT.get(state.stake, 1)
    dump = cache.base_dump(deck_key, stake_int)
    if bosses_used is not None:
        dump["bosses_used"] = {str(k): int(v) for k, v in bosses_used.items() if k and int(v) > 0}

    # Determine canonical sim State name
    if state.location == Location.SELECT:
        sim_state = "BLIND_SELECT"
    elif state.location == Location.SHOP:
        sim_state = "SHOP"
    elif state.location == Location.PACK:
        if state.active_pack is not None:
            sim_state = PACK_STATE_BY_TYPE.get(state.active_pack.booster_type, "TAROT_PACK")
        else:
            sim_state = "TAROT_PACK"
    elif state.location == Location.BLIND:
        sim_state = "ROUND_EVAL" if state.round_won else "SELECTING_HAND"
    else:
        sim_state = "BLIND_SELECT"

    cur_blind = state.current_blind
    is_boss_blind = cur_blind not in (BlindName.SMALL, BlindName.BIG)
    is_pack = sim_state.endswith("_PACK")
    pack_from_select = is_pack and state.pre_pack_location == Location.SELECT
    in_shop_ctx = sim_state == "SHOP" or (is_pack and not pack_from_select)

    # Rust `end_round` increments `ante` immediately on Boss defeat (before RoundEval & post-Boss Shop),
    # whereas Python `GameState` defers `ante += 1` until `NEXT_ROUND` (`pending_blind_advance`).
    post_boss_advance = is_boss_blind and (sim_state == "ROUND_EVAL" or in_shop_ctx)
    sim_ante = max(1, int(state.ante) + (1 if post_boss_advance else 0))

    # Rust increments `round` on `SelectBlind` (0 at init Small BlindSelect, 1 during Small Round/Eval/Shop/Big Select),
    # whereas Python increments `round` at `EndRound` (`state.round_advanced == True`).
    if sim_state == "BLIND_SELECT" and sim_ante == 1 and cur_blind == BlindName.SMALL and not state.round_advanced:
        sim_round = 0
    elif state.round_advanced and sim_state != "SELECTING_HAND":
        sim_round = max(0, int(state.round) - 1)
    else:
        sim_round = max(0 if sim_state == "BLIND_SELECT" and sim_ante == 1 else 1, int(state.round))

    dump["state"] = sim_state
    dump["ante"] = sim_ante
    dump["round"] = sim_round
    dump["dollars"] = int(state.money if state.money is not None else 4)
    dump["ecto_minus"] = int(state.ectoplasm_minus)
    dump["unused_discards"] = int(state.unused_discards)
    dump["skips"] = int(state.blinds_skipped)
    dump["won"] = bool(sim_ante > 8)
    dump["win_notified"] = bool(sim_ante > 8)

    # Economy & rules fields NOT recomputed by Rust `Game::update_derived()`
    active_jokers = [j for j in state.inventory.jokers if not j.debuffed]
    credit_cards = sum(1 for j in active_jokers if j.name == JokerName.CREDIT_CARD)
    to_the_moons = sum(1 for j in active_jokers if j.name == JokerName.TO_THE_MOON)
    oops_count = sum(1 for j in active_jokers if j.name == JokerName.OOPS_ALL_6S)
    dump["bankrupt_at"] = float(min(int(state.bankrupt_at), -20 * credit_cards))
    if VoucherName.MONEY_TREE in state.vouchers_redeemed:
        dump["interest_cap"] = 100.0
    elif VoucherName.SEED_MONEY in state.vouchers_redeemed:
        dump["interest_cap"] = 50.0
    else:
        dump["interest_cap"] = 25.0
    dump["interest_amount"] = float(1 + to_the_moons)
    dump["probabilities"] = float(2 ** oops_count)
    dump["hands_played"] = float(sum(int(v) for v in state.hand_play_counts.values()))
    dump["starting_deck_size"] = float(state.starting_deck_size or len(state.full_deck or []) or 52)

    # Round counters (aligned with Balatro 1.0.1o Lua `button_callbacks.lua:2929-2930, 2948`
    # and Rust `sim/src/flow/state.rs`: `cash_out` zeroes chips and resets hands_left/discards_left
    # to full base values upon entering SHOP, keeping them at base values through SHOP/BLIND_SELECT/PACK).
    in_round_or_eval = sim_state in ("SELECTING_HAND", "ROUND_EVAL")
    dump["chips"] = float(max(0, int(state.current_chips))) if in_round_or_eval else 0.0
    dump["round_dollars"] = _estimate_round_dollars(state) if sim_state == "ROUND_EVAL" else 0.0
    if in_round_or_eval:
        dump["hands_left"] = float(max(0, int(state.hands_left if state.hands_left is not None else state.base_hands)))
        dump["discards_left"] = float(max(0, int(state.discards_left if state.discards_left is not None else state.base_discards)))
    else:
        dump["hands_left"] = float(max(1, int(state.base_hands)))
        dump["discards_left"] = float(max(0, int(state.base_discards)))
    dump["hands_played_round"] = float(max(0, int(state.hands_played_this_round)))
    dump["discards_used"] = float(max(0, int(state.discards_used_this_round)))
    dump["rr_hands"] = float(max(1, int(state.base_hands)))
    dump["rr_discards"] = float(max(0, int(state.base_discards)))
    dump["temp_handsize"] = float(state.temp_hand_size_bonus) if state.temp_hand_size_bonus else 0.0
    dump["facing_blind"] = sim_state == "SELECTING_HAND"
    dump["last_blind_boss"] = bool(sim_state == "SELECTING_HAND" and is_boss_blind)

    # Dynamic joker target hints (write both `idol`/`mail` canonical keys and `idol_card`/`mail_card` sim keys)
    idol_r, idol_s = state.idol_card
    if idol_r == Rank.NONE:
        idol_r = Rank.ACE
    if idol_s == Suit.NONE:
        idol_s = Suit.SPADES
    dump["idol"] = {"rank": RANK_TO_ID[idol_r], "suit": SUIT_TO_SIM[idol_s][0]}
    dump["idol_card"] = {"rank": idol_r.value, "suit": SUIT_TO_SIM[idol_s][0], "id": RANK_TO_ID[idol_r]}
    mail_r = state.mail_card_rank if state.mail_card_rank != Rank.NONE else Rank.ACE
    dump["mail"] = RANK_TO_ID[mail_r]
    dump["mail_card"] = {"rank": mail_r.value, "id": RANK_TO_ID[mail_r]}
    anc_s = state.ancient_suit if state.ancient_suit != Suit.NONE else Suit.SPADES
    cas_s = state.castle_suit if state.castle_suit != Suit.NONE else Suit.SPADES
    dump["ancient"] = SUIT_TO_SIM[anc_s][0]
    dump["castle"] = SUIT_TO_SIM[cas_s][0]

    # Hand levels & most played
    most_played_name = "High Card"
    best_plays = -1
    for hand_enum in PokerHand:
        lvl = int(state.hand_levels.get(hand_enum, 1))
        played = int(state.hand_play_counts.get(hand_enum, 0))
        entry = dump["hands"][hand_enum.value]
        from game.balatro_models import POKER_HAND_DEFAULTS
        defaults = POKER_HAND_DEFAULTS[hand_enum]
        entry["level"] = lvl
        entry["chips"] = defaults.base_chips + (lvl - 1) * defaults.l_chips
        entry["mult"] = defaults.base_mult + (lvl - 1) * defaults.l_mult
        entry["played"] = played
        entry["played_this_round"] = 1 if hand_enum in state.hands_played_this_round_by_type else 0
        if played > best_plays:
            best_plays = played
            most_played_name = hand_enum.value
    dump["most_played"] = most_played_name
    last_h = getattr(state, "last_hand_played", None)
    if last_h is None and state.hands_played_this_round_by_type:
        last_h = next(iter(state.hands_played_this_round_by_type))
    if last_h is not None:
        dump["last_hand_played"] = last_h.value if hasattr(last_h, "value") else str(last_h)
    elif best_plays > 0:
        dump["last_hand_played"] = most_played_name
    else:
        dump["last_hand_played"] = None

    # Blind & BlindSelect (aligned with Rust Game state_json across BlindSelect / Round / RoundEval / Shop)
    boss_name = state.boss_blind or (cur_blind if is_boss_blind else BlindName.THE_HOOK)
    dump["blind_choices"]["Boss"] = BLIND_NAME_TO_KEY.get(boss_name, "bl_hook")
    dump["boss_rerolled"] = bool(getattr(state, "boss_rerolled_this_ante", False))

    if sim_state == "ROUND_EVAL":
        if cur_blind == BlindName.SMALL:
            on_deck = "Small"
            b_states = {"Small": "Defeated", "Big": "Upcoming", "Boss": "Upcoming"}
        elif cur_blind == BlindName.BIG:
            on_deck = "Big"
            b_states = {"Small": "Defeated", "Big": "Defeated", "Boss": "Upcoming"}
        else:
            on_deck = "Boss"
            b_states = {"Small": "Defeated", "Big": "Defeated", "Boss": "Defeated"}
    elif in_shop_ctx:
        if cur_blind == BlindName.SMALL:
            on_deck = "Small"
            b_states = {"Small": "Defeated", "Big": "Upcoming", "Boss": "Upcoming"}
        elif cur_blind == BlindName.BIG:
            on_deck = "Big"
            b_states = {"Small": "Defeated", "Big": "Defeated", "Boss": "Upcoming"}
        else:
            on_deck = "Small"
            b_states = {"Small": "Upcoming", "Big": "Upcoming", "Boss": "Upcoming"}
    else:
        if cur_blind == BlindName.SMALL:
            on_deck = "Small"
            b_states = {"Small": "Select" if sim_state != "SELECTING_HAND" else "Current", "Big": "Upcoming", "Boss": "Upcoming"}
        elif cur_blind == BlindName.BIG:
            on_deck = "Big"
            b_states = {"Small": "Defeated", "Big": "Select" if sim_state != "SELECTING_HAND" else "Current", "Boss": "Upcoming"}
        else:
            on_deck = "Boss"
            b_states = {"Small": "Defeated", "Big": "Defeated", "Boss": "Select" if sim_state != "SELECTING_HAND" else "Current"}

    dump["blind_states"] = b_states
    dump["blind_on_deck"] = on_deck
    dump["blind_selected"] = cur_blind.value if sim_state in ("SELECTING_HAND", "ROUND_EVAL", "SHOP") else None
    dump["blind_tags"] = {
        "Small": TAG_NAME_TO_KEY.get(state.small_blind_tag.value) if state.small_blind_tag else None,
        "Big": TAG_NAME_TO_KEY.get(state.big_blind_tag.value) if state.big_blind_tag else None,
    }

    target_chips = float(state.target_chips if state.target_chips is not None else state.compute_target_chips())
    b_def_mult = 1.0 if cur_blind == BlindName.SMALL else (1.5 if cur_blind == BlindName.BIG else (4.0 if cur_blind == BlindName.THE_WALL else (6.0 if cur_blind == BlindName.VIOLET_VESSEL else (1.0 if cur_blind == BlindName.THE_NEEDLE else 2.0))))
    b_def_dollars = 0 if (cur_blind == BlindName.SMALL and stake_int >= 2) else (3 if cur_blind == BlindName.SMALL else (4 if cur_blind == BlindName.BIG else 5))
    dump["blind"] = {
        "name": cur_blind.value if sim_state == "SELECTING_HAND" else "",
        "chips": max(1.0, target_chips) if sim_state == "SELECTING_HAND" else 0.0,
        "dollars": b_def_dollars if sim_state == "SELECTING_HAND" else 0,
        "mult": b_def_mult if sim_state == "SELECTING_HAND" else 0.0,
        "disabled": bool(state.boss_disabled) if sim_state == "SELECTING_HAND" else False,
        "triggered": False,
        "prepped": bool(state.fish_prepped or state.crimson_heart_prepped) if sim_state == "SELECTING_HAND" else False,
        "hands": [h.value for h in state.hands_played_this_round_by_type] if (sim_state == "SELECTING_HAND" and cur_blind == BlindName.THE_EYE) else [],
        "only_hand": state.locked_hand_type.value if (sim_state == "SELECTING_HAND" and cur_blind == BlindName.THE_MOUTH and state.locked_hand_type) else None,
        "discards_sub": float(getattr(state, "_water_discards_sub", 0)) if sim_state == "SELECTING_HAND" else 0.0,
        "hands_sub": float(getattr(state, "_needle_hands_sub", 0)) if sim_state == "SELECTING_HAND" else 0.0,
    }

    # Vouchers & Consumable history (include implied prerequisites for redeemed vouchers)
    redeemed_set: list[VoucherName] = []
    seen_v: set[VoucherName] = set()
    for vn in state.vouchers_redeemed:
        req = _VOUCHER_REQUIRES.get(vn)
        if req is not None and req not in seen_v:
            seen_v.add(req)
            redeemed_set.append(req)
        if vn not in seen_v:
            seen_v.add(vn)
            redeemed_set.append(vn)
    dump["used_vouchers"] = sorted(VOUCHER_NAME_TO_KEY[v.value] for v in redeemed_set if v.value in VOUCHER_NAME_TO_KEY)

    if state.last_tarot_planet is not None and state.last_tarot_planet.value in CONS_NAME_TO_KEY:
        dump["last_tarot_planet"] = CONS_NAME_TO_KEY[state.last_tarot_planet.value]
    else:
        dump["last_tarot_planet"] = None

    dump["gros_michel_extinct"] = bool(state.gros_michel_extinct)
    dump["consumeable_usage_total"] = {
        "tarot": int(state.tarots_used),
        "planet": len(state.unique_planets_used),
        "spectral": 0,
    }
    planet_keys = []
    for p in state.unique_planets_used:
        p_name = p.value if hasattr(p, "value") else str(p)
        if p_name in PLANET_NAME_TO_KEY:
            planet_keys.append(PLANET_NAME_TO_KEY[p_name])
    dump["planets_used"] = sorted(planet_keys)

    # Playing cards: split full_deck into hand, discard, draw_pile cleanly.
    # balatro_source/functions/state_events.lua:265-267 clears `played_this_ante` on Boss defeat before ROUND_EVAL.
    played_ante_ids = set() if post_boss_advance else {c.id for c in (state.played_cards_this_ante or []) if c.id}
    next_id = 1
    hand_dump: list[dict[str, Any]] = []
    discard_dump: list[dict[str, Any]] = []
    deck_dump: list[dict[str, Any]] = []
    in_hand_keys: set[int] = set()
    forced_rank = 1

    if sim_state in ("SELECTING_HAND", "TAROT_PACK", "PLANET_PACK", "SPECTRAL_PACK", "STANDARD_PACK", "BUFFOON_PACK"):
        for hc in state.hand.cards:
            fslot = None
            if hc.forced_selection:
                fslot = forced_rank
                forced_rank += 1
            pc = hc.card
            hand_dump.append(
                _serialize_playing_card_dump(
                    cache,
                    pc,
                    sort_id=next_id,
                    facing_back=bool(hc.facing_back),
                    forced_rank_slot=fslot,
                    in_hand=True,
                    played_this_ante=bool(pc.id and pc.id in played_ante_ids),
                )
            )
            if pc.id:
                in_hand_keys.add(pc.id)
            next_id += 1

        in_discard_keys: set[int] = set()
        for pc in state.discard_pile:
            discard_dump.append(
                _serialize_playing_card_dump(
                    cache,
                    pc,
                    sort_id=next_id,
                    in_discard=True,
                    played_this_ante=bool(pc.id and pc.id in played_ante_ids),
                )
            )
            if pc.id:
                in_discard_keys.add(pc.id)
            next_id += 1

        full = state.full_deck or []
        if full:
            for pc in full:
                if pc.id and (pc.id in in_hand_keys or pc.id in in_discard_keys):
                    continue
                deck_dump.append(
                    _serialize_playing_card_dump(
                        cache,
                        pc,
                        sort_id=next_id,
                        played_this_ante=bool(pc.id and pc.id in played_ante_ids),
                    )
                )
                next_id += 1
    else:
        # Outside round/pack: hand & discard are empty, full_deck is all in draw_pile
        full = state.full_deck or []
        for pc in full:
            deck_dump.append(
                _serialize_playing_card_dump(
                    cache,
                    pc,
                    sort_id=next_id,
                    played_this_ante=bool(pc.id and pc.id in played_ante_ids),
                )
            )
            next_id += 1
        if not deck_dump and state.deck_cards_count:
            # Keep non-empty deck fallback if full_deck wasn't populated
            for _ in range(int(state.deck_cards_count)):
                deck_dump.append(_serialize_playing_card_dump(cache, PlayingCard(rank=Rank.ACE, suit=Suit.SPADES), sort_id=next_id))
                next_id += 1

    # Jokers & Consumables
    jokers_dump: list[dict[str, Any]] = []
    for j in state.inventory.jokers:
        jokers_dump.append(_serialize_item_dump(cache, j, sort_id=next_id, state=state, added_to_deck=True))
        next_id += 1

    cons_dump: list[dict[str, Any]] = []
    for c in state.inventory.consumables:
        cons_dump.append(_serialize_item_dump(cache, c, sort_id=next_id, state=state, added_to_deck=True))
        next_id += 1

    # Shop & Pack areas
    shop_jokers_dump: list[dict[str, Any]] = []
    shop_vouchers_dump: list[dict[str, Any]] = []
    shop_booster_dump: list[dict[str, Any]] = []
    used_packs_dump: list[str] = []
    pack_cards_dump: list[dict[str, Any]] | None = None

    if sim_state == "SHOP" or sim_state.endswith("_PACK"):
        for sc_card in state.shop_cards:
            shop_jokers_dump.append(_serialize_item_dump(cache, sc_card, sort_id=next_id, state=state, added_to_deck=False))
            next_id += 1
        for sv_card in state.shop_vouchers[:1]:
            shop_vouchers_dump.append(_serialize_item_dump(cache, sv_card, sort_id=next_id, state=state, added_to_deck=False))
            next_id += 1
        for bp_i, bp_card in enumerate(state.shop_packs[:2]):
            shop_booster_dump.append(_serialize_item_dump(cache, bp_card, sort_id=next_id, state=state, booster_pos=bp_i, added_to_deck=False))
            used_packs_dump.append(booster_to_key(bp_card))
            next_id += 1

    if is_pack:
        pack_cards_dump = []
        for p_card in state.pack_cards:
            pack_cards_dump.append(_serialize_item_dump(cache, p_card, sort_id=next_id, state=state, added_to_deck=False))
            next_id += 1
        dump["pack_interrupt"] = "BLIND_SELECT" if pack_from_select else "SHOP"
        ap = state.active_pack
        dump["pack_size"] = int(ap.extra) if ap is not None else max(1, len(pack_cards_dump))
        dump["pack_choices"] = int(max(1, state.pack_choices_remaining or (ap.choose if ap is not None else 1)))
    else:
        dump["pack_interrupt"] = None
        dump["pack_size"] = 0
        dump["pack_choices"] = None

    dump["deck"] = deck_dump
    dump["hand"] = hand_dump
    dump["discard"] = discard_dump
    dump["jokers"] = jokers_dump
    dump["consumables"] = cons_dump
    dump["shop_jokers"] = shop_jokers_dump
    dump["shop_vouchers"] = shop_vouchers_dump
    dump["shop_booster"] = shop_booster_dump
    dump["used_packs"] = used_packs_dump
    dump["pack_cards"] = pack_cards_dump
    dump["sort_id"] = next_id + 1

    dump["shop_open"] = bool(in_shop_ctx)
    dump["shop_free"] = bool(state.coupon_shop_active)
    rr_cost = int(state.reroll_cost if state.reroll_cost is not None else state.base_reroll_cost)
    dump["reroll_cost"] = rr_cost
    dump["free_rerolls"] = int(state.free_rerolls)
    dump["rr_reroll_cost"] = int(state.base_reroll_cost)
    dump["shop_d6ed"] = bool(rr_cost == 0 and int(state.free_rerolls) == 0 and int(state.base_reroll_cost) > 0)
    dump["reroll_cost_increase"] = float(max(0, rr_cost - int(state.base_reroll_cost)))
    dump["discount_percent"] = int(state.discount_percent)
    overstock_bonus = int(VoucherName.OVERSTOCK in state.vouchers_redeemed) + int(
        VoucherName.OVERSTOCK_PLUS in state.vouchers_redeemed
    )
    dump["shop_joker_max"] = float(max(int(state.shop_size), 2 + overstock_bonus))
    dump["tarot_rate"] = float(state.tarot_rate)
    dump["planet_rate"] = float(state.planet_rate)
    dump["spectral_rate"] = float(state.spectral_rate)
    dump["playing_card_rate"] = float(state.playing_card_rate)
    dump["edition_rate"] = float(state.edition_rate)
    dump["voucher"] = shop_vouchers_dump[0]["key"] if shop_vouchers_dump else None

    # Limits: `inventory.joker_slots` / `consumable_slots` exclude Negative bonuses in Python.
    j_neg = sum(1 for j in state.inventory.jokers if j.edition == Edition.NEGATIVE)
    c_neg = sum(1 for c in state.inventory.consumables if c.edition == Edition.NEGATIVE)
    j_real = max(int(state.inventory.joker_slots), len(jokers_dump) - j_neg, 1)
    c_real = max(int(state.inventory.consumable_slots), len(cons_dump) - c_neg, 0)
    dump["joker_real_limit"] = j_real
    dump["joker_limit"] = j_real + j_neg
    dump["consumable_real_limit"] = c_real
    dump["consumable_limit"] = c_real + c_neg
    h_real = max(int(state.hand.max_size), len(hand_dump), 5)
    dump["hand_real_limit"] = h_real
    dump["hand_limit"] = h_real

    used_j_keys = {c["key"] for c in jokers_dump + cons_dump + shop_jokers_dump}
    used_j_keys.update(k for k in dump["used_vouchers"])
    dump["used_jokers"] = sorted(k for k in used_j_keys if k and k != "c_base" and not k.startswith("m_"))

    dump["tag_info"] = [
        {
            "key": TAG_NAME_TO_KEY[t.value],
            "triggered": False,
            "orbital": state.small_blind_orbital_hand.value if (t == SkipTag.ORBITAL_TAG and state.small_blind_orbital_hand) else None,
        }
        for t in state.active_tags
        if t.value in TAG_NAME_TO_KEY
    ]
    return dump


def joker_order_to_picks(jokers: list[Joker], raw_order: list[int]) -> list[int] | None:
    """Converts a `joker_order` perm (by id or 0-based index) into exact `min(5, nj)` `REORDER_JOKERS` picks."""
    nj = len(jokers)
    if nj < 2 or not raw_order or len(raw_order) != nj:
        return None
    by_id = {j.id: i for i, j in enumerate(jokers) if j.id}
    if len(by_id) == nj and all(x in by_id for x in raw_order):
        perm = [by_id[x] for x in raw_order]
    elif all(isinstance(x, int) and 0 <= x < nj for x in raw_order) and len(set(raw_order)) == nj:
        perm = list(raw_order)
    else:
        return None

    if perm == list(range(nj)):
        return None
    # AnteZero `SEL_VERB_REORDER_JOKERS` requires exactly `k = min(5, nj)` picks (`lo = hi = k`).
    k = min(5, nj)
    prefix = perm[:k]
    rest = [i for i in range(nj) if i not in prefix]
    if prefix + rest == perm:
        return prefix
    return None


def _match_selected_hand_indices(state: GameState, selected: list[PlayingCard]) -> list[int] | None:
    """Maps `action.selected_cards` to 0-based unforced indices in `state.hand.cards`."""
    if not selected:
        return []
    hand_cards = state.hand.cards
    used: set[int] = set()
    indices: list[int] = []
    for target in selected:
        matched_idx = None
        # Pass 1: exact card id match
        if target.id:
            for idx, hc in enumerate(hand_cards):
                if idx not in used and not hc.forced_selection and hc.card.id == target.id:
                    matched_idx = idx
                    break
        # Pass 2: rank + suit + enhancement + edition + seal match
        if matched_idx is None:
            for idx, hc in enumerate(hand_cards):
                if idx in used or hc.forced_selection:
                    continue
                pc = hc.card
                if (
                    pc.rank == target.rank
                    and pc.suit == target.suit
                    and pc.enhancement == target.enhancement
                    and pc.edition == target.edition
                    and pc.seal == target.seal
                ):
                    matched_idx = idx
                    break
        # Pass 3: rank + suit only fallback
        if matched_idx is None:
            for idx, hc in enumerate(hand_cards):
                if idx in used or hc.forced_selection:
                    continue
                pc = hc.card
                if pc.rank == target.rank and pc.suit == target.suit:
                    matched_idx = idx
                    break
        if matched_idx is None:
            return None
        used.add(matched_idx)
        indices.append(matched_idx)
    return sorted(indices)


@dataclass(frozen=True, slots=True)
class EncodedTransition:
    """Single validated transition ready for Behavior Cloning."""

    x: np.ndarray            # float32 (full_obs_dim,)
    mask: np.ndarray         # bool (152,)
    action: int              # 0..151
    specs: np.ndarray        # int32 (32, 3)
    picks: np.ndarray        # int32 (5,) padded with -1
    pick_masks: np.ndarray   # int32 (5,)
    action_vec_sp: np.ndarray  # int32 (4,) = [verb, lo, hi, elig]
    ante: int
    action_name: str
    value_target: float
    shop_clean: bool = True


def compute_pick_masks(
    policy_sel_vmap: torch.Tensor,
    policy_sel_ht: torch.Tensor,
    action: int,
    picks: list[int],
    specs: np.ndarray,
    hctx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Computes `(action_sp (4,), pick_masks (5,))` identical to `Policy.act`."""
    vi = int(policy_sel_vmap[action].item())
    if vi < 0:
        return np.array([-1, 0, -1, 0], dtype=np.int32), np.zeros(5, dtype=np.int32)
    lo, hi, elig = int(specs[vi, 0]), int(specs[vi, 1]), int(specs[vi, 2])
    if hi < 0:
        return np.array([vi, lo, -1, elig], dtype=np.int32), np.zeros(5, dtype=np.int32)

    tgt = int(policy_sel_ht[vi].item())
    hctx_t = torch.from_numpy(hctx[None]).long()
    tgt_t = torch.tensor([tgt], dtype=torch.long)
    masker = HS.HandMasker(hctx_t, tgt_t, boss=True, ctx_host=hctx[None])

    chosen = torch.zeros(1, 24, dtype=torch.bool)
    ok_vec = ((torch.tensor([elig], dtype=torch.long)[:, None] >> torch.arange(24)) & 1).bool()
    count = 0
    done = False
    pm_list: list[int] = []
    for k in range(5):
        allow = torch.cat([ok_vec & ~chosen & (torch.tensor([count]) < hi)[:, None], (torch.tensor([count]) >= lo)[:, None]], dim=1)
        if bool(masker.active[0]):
            card_ok, stop_ok = masker.card_stop(chosen)
            allow = torch.cat([card_ok, stop_ok[:, None]], dim=1)
        allow[:, 24] |= done | ~allow[:, :24].any(1)
        pm_list.append(int(HS.pack_allow(allow)[0].item()))
        if k < len(picks) and picks[k] >= 0 and not done:
            chosen[0, picks[k]] = True
            count += 1
        else:
            done = True
    return np.array([vi, lo, hi, elig], dtype=np.int32), np.asarray(pm_list, dtype=np.int32)


def encode_step(
    env: BalatroEnv,
    pre_state: GameState,
    action: Action,
    *,
    post_state: GameState | None = None,
    value_target: float,
    sel_vmap: torch.Tensor,
    sel_ht: torch.Tensor,
    skip_forced: bool = True,
    bosses_used: dict[str, int] | None = None,
) -> tuple[list[EncodedTransition], str | None]:
    """Converts `(pre_state, action)` into 0, 1, or 2 validated `EncodedTransition` steps.

    If `action.joker_order` reorders `jokers`, emits an initial `REORDER_JOKERS` step followed
    by the main action (or just the main action if joker order is unchanged). Returns `(steps, error_reason)`.
    """
    at = action.type
    if at in (ActionType.END_ROUND, ActionType.SORT_RANK, ActionType.SORT_SUIT, ActionType.RUN_INFO, ActionType.OPEN_OPTIONS, ActionType.PLAY_GAME, ActionType.SETUP_TEST_SUITE):
        return [], None

    hydrated = hydrate_state_with_action_obs(pre_state, action, post_state=post_state)
    transitions: list[EncodedTransition] = []

    # 1. Optional preceding joker reorder step
    j_picks = None
    raw_order = action.joker_order or ((action.metadata or {}).get("joker_order") if action.metadata else None)
    if raw_order and len(hydrated.inventory.jokers) >= 2:
        j_picks = joker_order_to_picks(hydrated.inventory.jokers, list(raw_order))

    working_state = hydrated
    if j_picks is not None:
        dump_j = build_state_dump(hydrated, bosses_used=bosses_used)
        try:
            _, info_j = env.load_state_json(json.dumps(dump_j))
        except Exception as exc:
            return [], f"load_joker_state_error:{exc}"
        mask_j = info_j["action_mask"]
        if mask_j[_ACT_REORDER_JOKERS]:
            probe = env.step((_ACT_REORDER_JOKERS, j_picks))
            if not probe[4]["illegal"]:
                # Reload before reordering to capture exact pre-reorder obs
                _, info_j = env.load_state_json(json.dumps(dump_j))
                padded_j = np.full(5, -1, dtype=np.int32)
                padded_j[: len(j_picks)] = j_picks
                sp_j, pm_j = compute_pick_masks(
                    sel_vmap, sel_ht, _ACT_REORDER_JOKERS, j_picks, info_j["sel_spec"], info_j["hand_ctx"]
                )
                obs_shop_meta = ((action.metadata or {}).get("observed_shop") or {})
                is_shop_clean_j = bool(
                    hydrated.location != Location.SHOP
                    or hydrated.shop_cards
                    or obs_shop_meta.get("cards")
                )
                transitions.append(
                    EncodedTransition(
                        x=env.full_obs.astype(np.float32),
                        mask=info_j["action_mask"].copy(),
                        action=_ACT_REORDER_JOKERS,
                        specs=info_j["sel_spec"].copy(),
                        picks=padded_j,
                        pick_masks=pm_j,
                        action_vec_sp=sp_j,
                        ante=int(hydrated.ante),
                        action_name=ACTIONS[_ACT_REORDER_JOKERS],
                        value_target=float(value_target),
                        shop_clean=is_shop_clean_j,
                    )
                )
                # Mutate shallow copy of jokers so main action sees updated order
                working_state = copy.copy(hydrated)
                working_state.inventory = copy.copy(hydrated.inventory)
                rest = [i for i in range(len(hydrated.inventory.jokers)) if i not in j_picks]
                working_state.inventory.jokers = [hydrated.inventory.jokers[i] for i in j_picks + rest]

    # 2. Main action
    dump = build_state_dump(working_state, bosses_used=bosses_used)
    try:
        _, info = env.load_state_json(json.dumps(dump))
    except Exception as exc:
        return [], f"load_state_error:{exc}"

    mask = info["action_mask"]
    picks: list[int] = []
    act_id: int | None = None

    if at == ActionType.SELECT_BLIND:
        act_id = _ACT_SELECT_BLIND
    elif at == ActionType.SKIP_BLIND:
        act_id = _ACT_SKIP_BLIND
    elif at == ActionType.REROLL_BOSS:
        act_id = _ACT_REROLL_BOSS
    elif at == ActionType.CASH_OUT:
        # Rust BalEnv now exposes State::RoundEval whenever end-of-round actions (USE_CONS / SELL / REORDER)
        # are legal, and auto-advances only when CASH_OUT is forced (mask.sum() == 1), matching skip_forced=True.
        act_id = _ACT_CASH_OUT
    elif at == ActionType.NEXT_ROUND:
        act_id = _ACT_END_SHOP
    elif at == ActionType.REROLL_SHOP:
        act_id = _ACT_REROLL
    elif at == ActionType.SKIP_PACK:
        act_id = _ACT_SKIP_PACK
    elif at in (ActionType.BUY_CARD, ActionType.BUY_AND_USE, ActionType.OPEN_PACK, ActionType.REDEEM_VOUCHER):
        tgt = action.target_idx
        if tgt is None:
            if at == ActionType.REDEEM_VOUCHER and working_state.shop_vouchers:
                tgt = 0
            elif at in (ActionType.BUY_CARD, ActionType.BUY_AND_USE) and len(working_state.shop_cards) == 1:
                tgt = 0
            elif at == ActionType.OPEN_PACK and len(working_state.shop_packs) == 1:
                tgt = 0
        if tgt is None or tgt < 0:
            return transitions, f"missing_target:{at.value}"
        if at == ActionType.BUY_CARD:
            act_id = _ACT_BUY + int(tgt)
        elif at == ActionType.BUY_AND_USE:
            act_id = _ACT_BUY_USE + int(tgt)
        elif at == ActionType.REDEEM_VOUCHER:
            act_id = _ACT_REDEEM + int(tgt)
        else:
            act_id = _ACT_OPEN + int(tgt)
    elif at == ActionType.SELL_CARD:
        tgt = action.target_idx
        if tgt is None or tgt < 0:
            return transitions, "sell_missing_target"
        if tgt < len(working_state.inventory.jokers):
            act_id = _ACT_SELL_JOKER + int(tgt)
        else:
            c_idx = int(tgt) - len(working_state.inventory.jokers)
            act_id = _ACT_SELL_CONS + c_idx
    elif at in (ActionType.USE_CONSUMABLE, ActionType.USE_IN_PACK):
        tgt = action.target_idx
        if at == ActionType.USE_CONSUMABLE:
            tc = _parse_target_card((action.metadata or {}).get("target_card"))
            tc_name = getattr(tc, "name", None)
            if tc_name is not None and working_state.inventory.consumables:
                cur_ok = (
                    tgt is not None
                    and 0 <= tgt < len(working_state.inventory.consumables)
                    and working_state.inventory.consumables[tgt].name == tc_name
                )
                if not cur_ok:
                    for c_i, c_obj in enumerate(working_state.inventory.consumables):
                        if c_obj.name == tc_name:
                            tgt = c_i
                            break
        if tgt is None or tgt < 0:
            return transitions, f"missing_target:{at.value}"
        base = _ACT_USE_CONS if at == ActionType.USE_CONSUMABLE else _ACT_PICK
        act_id = base + int(tgt)
        sel_idxs = _match_selected_hand_indices(working_state, action.selected_cards)
        if sel_idxs is None:
            return transitions, "unmatched_consumable_targets"
        # Check if Death tarot: AnteZero expects [template(right), victim(left)]
        card_obj = (
            working_state.inventory.consumables[tgt]
            if (at == ActionType.USE_CONSUMABLE and tgt < len(working_state.inventory.consumables))
            else (working_state.pack_cards[tgt] if (at == ActionType.USE_IN_PACK and tgt < len(working_state.pack_cards)) else None)
        )
        if getattr(card_obj, "name", None) == TarotName.DEATH and len(sel_idxs) == 2:
            sel_idxs = [max(sel_idxs), min(sel_idxs)]
        picks = sel_idxs
    elif at in (ActionType.PLAY_HAND, ActionType.DISCARD):
        sel_idxs = _match_selected_hand_indices(working_state, action.selected_cards)
        if sel_idxs is None:
            return transitions, "unmatched_hand_cards"
        picks = sel_idxs
        if at == ActionType.DISCARD:
            act_id = _ACT_DISCARD
        else:
            # Prefer declared-hand verb (PLAY_FLUSH..PLAY_PAIR) when all played cards are face-up
            act_id = _ACT_PLAY
            sel_objs = list(action.selected_cards)
            if sel_objs and all(c.rank != Rank.NONE and (c.suit != Suit.NONE or c.enhancement == Enhancement.STONE) for c in sel_objs):
                try:
                    hand_type = evaluate_poker_hand(
                        sel_objs,
                        jokers=working_state.inventory.jokers,
                    )
                    if hand_type != PokerHand.HIGH_CARD and hand_type.value in HANDS:
                        cand_act = _ACT_PLAY_HAND + HANDS.index(hand_type.value)
                        if mask[cand_act]:
                            # Verify picks satisfy declared hand legality inside simulator
                            probe = env.step((cand_act, picks))
                            if not probe[4]["illegal"]:
                                act_id = cand_act
                            # Reload exact pre-action state for clean final check
                            _, info = env.load_state_json(json.dumps(dump))
                            mask = info["action_mask"]
                except Exception:
                    act_id = _ACT_PLAY

    if act_id is None or act_id < 0 or act_id >= len(mask) or not bool(mask[act_id]):
        return transitions, f"illegal_action:{at.value}({act_id})"

    # Final validation step inside Rust simulator
    x_pre = env.full_obs.astype(np.float32)
    mask_pre = mask.copy()
    specs_pre = info["sel_spec"].copy()
    hctx_pre = info["hand_ctx"].copy()

    probe_out = env.step((act_id, picks))
    if probe_out[4]["illegal"]:
        return transitions, f"illegal_picks:{ACTIONS[act_id]}({picks})"

    padded = np.full(5, -1, dtype=np.int32)
    if picks:
        padded[: min(5, len(picks))] = picks[:5]
    sp_vec, pm_vec = compute_pick_masks(sel_vmap, sel_ht, act_id, picks, specs_pre, hctx_pre)

    def _pm_allows(pk_list: list[int], pm: np.ndarray) -> bool:
        if int(sp_vec[0]) < 0 or int(sp_vec[2]) < 0:
            return True
        for k, p in enumerate(pk_list[:5]):
            if not ((int(pm[k]) >> int(p)) & 1):
                return False
        if len(pk_list) < 5:
            if not ((int(pm[len(pk_list)]) >> 24) & 1):
                return False
        return True

    # If a declared-hand verb (e.g., Four Fingers cross-suit Straight Flush) disagrees with
    # `HandMasker`'s single-suit mask, fall back cleanly to generic `PLAY` so BC never sees `-1e9`.
    if act_id >= _ACT_PLAY_HAND and not _pm_allows(picks, pm_vec):
        act_id = _ACT_PLAY
        sp_vec, pm_vec = compute_pick_masks(sel_vmap, sel_ht, act_id, picks, specs_pre, hctx_pre)
    if not _pm_allows(picks, pm_vec):
        return transitions, f"pick_mask_mismatch:{ACTIONS[act_id]}({picks})"

    # In RL, BalEnv::auto_advance skips states with a single parameter-free legal action.
    if skip_forced and int(mask_pre.sum()) <= 1 and int(sp_vec[0]) < 0:
        return transitions, None
    obs_shop_meta = ((action.metadata or {}).get("observed_shop") or {})
    is_shop_clean = bool(
        working_state.location != Location.SHOP
        or working_state.shop_cards
        or obs_shop_meta.get("cards")
        or (at == ActionType.NEXT_ROUND and working_state.shop_packs)
    )
    transitions.append(
        EncodedTransition(
            x=x_pre,
            mask=mask_pre,
            action=act_id,
            specs=specs_pre,
            picks=padded,
            pick_masks=pm_vec,
            action_vec_sp=sp_vec,
            ante=int(working_state.ante),
            action_name=ACTIONS[act_id],
            value_target=float(value_target),
            shop_clean=is_shop_clean,
        )
    )
    return transitions, None
