"""Declarative semantic entity encoder (`ent_enc="rolemat"`, `ent_role_fix=True`, `ent_delta_wd=0.0`).

Computes a `(N_CENTER + 1, d)` entity table from structured Balatro mechanics:
    table[id] = sum_r (W_role_r @ concept_r[id]) + delta_id[id]
where:
  - Every entity ID `row = ids.json["center"][key] + 1` (row 0 = padding/absent).
  - Concepts cover family (13 types), multi-hot mechanic roles (28 roles), suit ref (0..5),
    poker hand ref (0..12), rank-group ref (0..8), and rarity/tier (0..4).
  - `ent_role_fix=True`: all concept embeddings & role projection matrices are initialized at
    trunk scale (`std=0.02`) so roles and per-ID residuals `delta_id` move in lockstep.
  - `ent_delta_wd=0.0`: `delta_id` and all concept `nn.Embedding` tables are routed to
    `Adam(eps=1e-8, wd=0.0)` by `training/models/optim.py`.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..sim.env import IDS

CENTER_MAP: dict[str, int] = dict(IDS["center"])

# 13 entity families
FAMILIES: dict[str, int] = {
    "pad": 0,
    "deck": 1,
    "base": 2,
    "edition": 3,
    "enhancement": 4,
    "joker": 5,
    "tarot": 6,
    "planet": 7,
    "spectral": 8,
    "voucher": 9,
    "pack_arcana": 10,
    "pack_celestial": 11,
    "pack_buffoon": 12,
    "pack_standard": 13,
    "pack_spectral": 14,
    "other": 15,
}
N_FAMILIES = len(FAMILIES)

# 28 mechanic roles (multi-hot)
ROLES: tuple[str, ...] = (
    "chips",            # 0
    "mult",             # 1
    "xmult",            # 2
    "retrigger",        # 3
    "econ",             # 4
    "scaling",          # 5
    "copy",             # 6
    "consumable_gen",   # 7
    "deck_fix",         # 8
    "hand_size",        # 9
    "hands_discards",   # 10
    "boss_utility",     # 11
    "prob_luck",        # 12
    "face_synergy",     # 13
    "rank_synergy",     # 14
    "suit_synergy",     # 15
    "hand_type_syn",    # 16
    "held_in_hand",     # 17
    "on_discard",       # 18
    "on_play",          # 19
    "on_shop",          # 20
    "destroy_card",     # 21
    "enhance_card",     # 22
    "edition_seal",     # 23
    "joker_gen_mod",    # 24
    "planet_syn",       # 25
    "tarot_syn",        # 26
    "spectral_syn",     # 27
)
ROLE_IDX: dict[str, int] = {r: i for i, r in enumerate(ROLES)}
N_ROLES = len(ROLES)

# Poker hand refs: 0..11 matching PLANET_HANDS / HAND_INDEX, 12 = none
PLANET_HAND_REF: dict[str, int] = {
    "c_eris": 0, "c_ceres": 1, "c_planet_x": 2, "c_neptune": 3,
    "c_mars": 4, "c_earth": 5, "c_jupiter": 6, "c_saturn": 7,
    "c_venus": 8, "c_uranus": 9, "c_mercury": 10, "c_pluto": 11,
}
JOKER_HAND_REF: dict[str, int] = {
    "j_jolly": 10, "j_sly": 10, "j_duo": 10,
    "j_zany": 8, "j_wily": 8, "j_trio": 8,
    "j_mad": 9, "j_clever": 9, "j_trousers": 9,
    "j_crazy": 7, "j_devious": 7, "j_order": 7,
    "j_droll": 6, "j_crafty": 6, "j_tribe": 6,
    "j_family": 4, "j_seance": 3, "j_superposition": 7,
    "j_runner": 7, "j_shortcut": 7, "j_four_fingers": 6,
}

# Suit refs: 0=none, 1=spades, 2=hearts, 3=clubs, 4=diamonds, 5=all/wild
SUIT_REF: dict[str, int] = {
    "j_wrathful_joker": 1, "j_arrowhead": 1, "c_world": 1,
    "j_lusty_joker": 2, "j_bloodstone": 2, "c_sun": 2,
    "j_gluttenous_joker": 3, "j_onyx_agate": 3, "c_moon": 3,
    "j_greedy_joker": 4, "j_rough_gem": 4, "c_star": 4,
    "j_ancient": 5, "j_flower_pot": 5, "j_blackboard": 5,
    "j_smeared": 5, "j_seeing_double": 5, "m_wild": 5, "c_lovers": 5,
    "c_sigil": 5, "j_castle": 5,
}

# Rank-group refs: 0=none, 1=face(JQK), 2=even, 3=odd, 4=fib(A2358), 5=ace, 6=low(2-5), 7=king/queen, 8=num_specific
RANK_REF: dict[str, int] = {
    "j_scary_face": 1, "j_smiley": 1, "j_sock_and_buskin": 1, "j_business": 1,
    "j_faceless": 1, "j_photograph": 1, "j_midas_mask": 1, "j_pareidolia": 1,
    "j_ride_the_bus": 1, "j_caino": 1, "j_reserved_parking": 1,
    "j_even_steven": 2, "j_odd_todd": 3, "j_fibonacci": 4,
    "j_scholar": 5, "j_superposition": 5, "j_hack": 6, "j_wee": 6,
    "j_baron": 7, "j_shoot_the_moon": 7, "j_triboulet": 7,
    "j_walkie_talkie": 8, "j_sixth_sense": 8, "j_8_ball": 8, "j_cloud_9": 8,
    "j_hit_the_road": 8, "j_idol": 8, "j_mail": 8,
}

# Declarative role sets for every Balatro Joker (all 150)
JOKER_SPECS: dict[str, tuple[int, tuple[str, ...]]] = {
    # (rarity: 1=Common, 2=Uncommon, 3=Rare, 4=Legendary, roles)
    "j_8_ball": (1, ("prob_luck", "consumable_gen", "tarot_syn", "rank_synergy", "on_play")),
    "j_abstract": (1, ("mult", "joker_gen_mod")),
    "j_acrobat": (2, ("xmult", "hands_discards", "on_play")),
    "j_ancient": (3, ("xmult", "suit_synergy", "on_play")),
    "j_arrowhead": (2, ("chips", "suit_synergy", "on_play")),
    "j_astronomer": (2, ("econ", "planet_syn", "on_shop")),
    "j_banner": (1, ("chips", "hands_discards")),
    "j_baron": (3, ("xmult", "held_in_hand", "rank_synergy")),
    "j_baseball": (3, ("xmult", "joker_gen_mod")),
    "j_blackboard": (2, ("xmult", "held_in_hand", "suit_synergy")),
    "j_bloodstone": (2, ("xmult", "prob_luck", "suit_synergy", "on_play")),
    "j_blue_joker": (1, ("chips", "deck_fix")),
    "j_blueprint": (3, ("copy", "joker_gen_mod")),
    "j_bootstraps": (2, ("mult", "econ")),
    "j_brainstorm": (3, ("copy", "joker_gen_mod")),
    "j_bull": (2, ("chips", "econ")),
    "j_burglar": (2, ("hands_discards", "boss_utility")),
    "j_burnt": (3, ("scaling", "planet_syn", "on_discard", "hand_type_syn")),
    "j_business": (1, ("econ", "prob_luck", "face_synergy", "on_play")),
    "j_caino": (4, ("xmult", "scaling", "destroy_card", "face_synergy")),
    "j_campfire": (3, ("xmult", "scaling", "on_shop", "econ")),
    "j_card_sharp": (2, ("xmult", "hand_type_syn", "on_play")),
    "j_cartomancer": (2, ("consumable_gen", "tarot_syn")),
    "j_castle": (2, ("chips", "scaling", "suit_synergy", "on_discard")),
    "j_cavendish": (1, ("xmult", "prob_luck")),
    "j_ceremonial": (2, ("mult", "scaling", "joker_gen_mod")),
    "j_certificate": (2, ("deck_fix", "edition_seal")),
    "j_chaos": (1, ("econ", "on_shop")),
    "j_chicot": (4, ("boss_utility",)),
    "j_clever": (1, ("chips", "hand_type_syn")),
    "j_cloud_9": (2, ("econ", "rank_synergy", "deck_fix")),
    "j_constellation": (2, ("xmult", "scaling", "planet_syn")),
    "j_crafty": (1, ("chips", "hand_type_syn")),
    "j_crazy": (1, ("mult", "hand_type_syn")),
    "j_credit_card": (1, ("econ", "on_shop")),
    "j_delayed_grat": (1, ("econ", "hands_discards", "on_discard")),
    "j_devious": (1, ("chips", "hand_type_syn")),
    "j_diet_cola": (2, ("econ", "on_shop")),
    "j_dna": (3, ("copy", "deck_fix", "on_play")),
    "j_drivers_license": (3, ("xmult", "enhance_card", "deck_fix")),
    "j_droll": (1, ("mult", "hand_type_syn")),
    "j_drunkard": (1, ("hands_discards",)),
    "j_duo": (3, ("xmult", "hand_type_syn")),
    "j_dusk": (2, ("retrigger", "hands_discards", "on_play")),
    "j_egg": (1, ("econ", "scaling")),
    "j_erosion": (2, ("mult", "destroy_card", "deck_fix")),
    "j_even_steven": (1, ("mult", "rank_synergy", "on_play")),
    "j_faceless": (1, ("econ", "face_synergy", "on_discard")),
    "j_family": (3, ("xmult", "hand_type_syn")),
    "j_fibonacci": (2, ("mult", "rank_synergy", "on_play")),
    "j_flash": (2, ("mult", "scaling", "on_shop")),
    "j_flower_pot": (2, ("xmult", "suit_synergy", "on_play")),
    "j_fortune_teller": (1, ("mult", "scaling", "tarot_syn")),
    "j_four_fingers": (2, ("hand_type_syn", "suit_synergy")),
    "j_gift": (2, ("econ", "scaling", "joker_gen_mod")),
    "j_glass": (2, ("xmult", "scaling", "destroy_card", "enhance_card")),
    "j_gluttenous_joker": (1, ("mult", "suit_synergy", "on_play")),
    "j_golden": (1, ("econ",)),
    "j_greedy_joker": (1, ("mult", "suit_synergy", "on_play")),
    "j_green_joker": (1, ("mult", "scaling", "hands_discards", "on_play", "on_discard")),
    "j_gros_michel": (1, ("mult", "prob_luck")),
    "j_hack": (2, ("retrigger", "rank_synergy", "on_play")),
    "j_half": (1, ("mult", "on_play")),
    "j_hallucination": (1, ("prob_luck", "consumable_gen", "tarot_syn", "on_shop")),
    "j_hanging_chad": (1, ("retrigger", "on_play")),
    "j_hiker": (2, ("chips", "scaling", "on_play", "deck_fix")),
    "j_hit_the_road": (3, ("xmult", "scaling", "rank_synergy", "on_discard")),
    "j_hologram": (2, ("xmult", "scaling", "deck_fix")),
    "j_ice_cream": (1, ("chips",)),
    "j_idol": (2, ("xmult", "rank_synergy", "suit_synergy", "on_play")),
    "j_invisible": (3, ("copy", "joker_gen_mod", "scaling")),
    "j_joker": (1, ("mult",)),
    "j_jolly": (1, ("mult", "hand_type_syn")),
    "j_juggler": (1, ("hand_size",)),
    "j_loyalty_card": (2, ("xmult", "on_play")),
    "j_luchador": (2, ("boss_utility",)),
    "j_lucky_cat": (2, ("xmult", "scaling", "prob_luck", "enhance_card")),
    "j_lusty_joker": (1, ("mult", "suit_synergy", "on_play")),
    "j_mad": (1, ("mult", "hand_type_syn")),
    "j_madness": (2, ("xmult", "scaling", "joker_gen_mod")),
    "j_mail": (1, ("econ", "rank_synergy", "on_discard")),
    "j_marble": (2, ("deck_fix", "enhance_card")),
    "j_matador": (2, ("econ", "boss_utility")),
    "j_merry_andy": (2, ("hands_discards", "hand_size")),
    "j_midas_mask": (2, ("enhance_card", "face_synergy", "econ", "on_play")),
    "j_mime": (2, ("retrigger", "held_in_hand")),
    "j_misprint": (1, ("mult", "prob_luck")),
    "j_mr_bones": (2, ("boss_utility",)),
    "j_mystic_summit": (1, ("mult", "hands_discards")),
    "j_obelisk": (3, ("xmult", "scaling", "hand_type_syn", "on_play")),
    "j_odd_todd": (1, ("chips", "rank_synergy", "on_play")),
    "j_onyx_agate": (2, ("mult", "suit_synergy", "on_play")),
    "j_oops": (2, ("prob_luck",)),
    "j_order": (3, ("xmult", "hand_type_syn")),
    "j_pareidolia": (2, ("face_synergy",)),
    "j_perkeo": (4, ("copy", "consumable_gen", "edition_seal", "on_shop")),
    "j_photograph": (1, ("xmult", "face_synergy", "on_play")),
    "j_popcorn": (1, ("mult",)),
    "j_raised_fist": (1, ("mult", "held_in_hand")),
    "j_ramen": (2, ("xmult", "on_discard")),
    "j_red_card": (1, ("mult", "scaling", "on_shop")),
    "j_reserved_parking": (1, ("econ", "prob_luck", "held_in_hand", "face_synergy")),
    "j_ride_the_bus": (1, ("mult", "scaling", "face_synergy", "on_play")),
    "j_riff_raff": (1, ("joker_gen_mod", "econ")),
    "j_ring_master": (2, ("on_shop", "copy", "joker_gen_mod")),
    "j_rocket": (2, ("econ", "scaling", "boss_utility")),
    "j_rough_gem": (2, ("econ", "suit_synergy", "on_play")),
    "j_runner": (1, ("chips", "scaling", "hand_type_syn", "on_play")),
    "j_satellite": (2, ("econ", "scaling", "planet_syn")),
    "j_scary_face": (1, ("chips", "face_synergy", "on_play")),
    "j_scholar": (1, ("chips", "mult", "rank_synergy", "on_play")),
    "j_seance": (2, ("consumable_gen", "spectral_syn", "hand_type_syn", "on_play")),
    "j_seeing_double": (2, ("xmult", "suit_synergy", "on_play")),
    "j_selzer": (2, ("retrigger", "on_play")),
    "j_shoot_the_moon": (1, ("mult", "held_in_hand", "rank_synergy")),
    "j_shortcut": (2, ("hand_type_syn",)),
    "j_sixth_sense": (2, ("destroy_card", "consumable_gen", "spectral_syn", "rank_synergy", "on_play")),
    "j_sly": (1, ("chips", "hand_type_syn")),
    "j_smeared": (2, ("suit_synergy", "hand_type_syn")),
    "j_smiley": (1, ("mult", "face_synergy", "on_play")),
    "j_sock_and_buskin": (2, ("retrigger", "face_synergy", "on_play")),
    "j_space": (2, ("prob_luck", "planet_syn", "hand_type_syn", "on_play")),
    "j_splash": (1, ("on_play", "chips")),
    "j_square": (1, ("chips", "scaling", "on_play")),
    "j_steel_joker": (2, ("xmult", "enhance_card", "deck_fix")),
    "j_stencil": (2, ("xmult", "joker_gen_mod")),
    "j_stone": (2, ("chips", "enhance_card", "deck_fix")),
    "j_stuntman": (3, ("chips", "hand_size")),
    "j_supernova": (1, ("mult", "hand_type_syn", "scaling")),
    "j_superposition": (1, ("consumable_gen", "tarot_syn", "hand_type_syn", "rank_synergy")),
    "j_swashbuckler": (1, ("mult", "econ", "joker_gen_mod")),
    "j_throwback": (2, ("xmult", "scaling")),
    "j_ticket": (1, ("econ", "enhance_card", "on_play")),
    "j_to_the_moon": (2, ("econ",)),
    "j_todo_list": (1, ("econ", "hand_type_syn", "on_play")),
    "j_trading": (2, ("econ", "destroy_card", "deck_fix", "on_discard")),
    "j_tribe": (3, ("xmult", "hand_type_syn")),
    "j_triboulet": (4, ("xmult", "face_synergy", "rank_synergy", "on_play")),
    "j_trio": (3, ("xmult", "hand_type_syn")),
    "j_troubadour": (2, ("hand_size", "hands_discards")),
    "j_trousers": (2, ("mult", "scaling", "hand_type_syn", "on_play")),
    "j_turtle_bean": (2, ("hand_size",)),
    "j_vagabond": (3, ("econ", "consumable_gen", "tarot_syn")),
    "j_vampire": (2, ("xmult", "scaling", "enhance_card", "on_play")),
    "j_walkie_talkie": (1, ("chips", "mult", "rank_synergy", "on_play")),
    "j_wee": (3, ("chips", "scaling", "rank_synergy", "on_play")),
    "j_wily": (1, ("chips", "hand_type_syn")),
    "j_wrathful_joker": (1, ("mult", "suit_synergy", "on_play")),
    "j_yorick": (4, ("xmult", "scaling", "on_discard")),
    "j_zany": (1, ("mult", "hand_type_syn")),
}

TAROT_SPECS: dict[str, tuple[str, ...]] = {
    "c_fool": ("consumable_gen", "tarot_syn", "planet_syn", "copy"),
    "c_magician": ("enhance_card", "prob_luck", "econ", "mult", "tarot_syn"),
    "c_high_priestess": ("consumable_gen", "planet_syn", "tarot_syn"),
    "c_empress": ("enhance_card", "mult", "tarot_syn"),
    "c_heirophant": ("enhance_card", "chips", "tarot_syn"),
    "c_lovers": ("enhance_card", "suit_synergy", "tarot_syn"),
    "c_chariot": ("enhance_card", "xmult", "held_in_hand", "tarot_syn"),
    "c_justice": ("enhance_card", "xmult", "destroy_card", "tarot_syn"),
    "c_hermit": ("econ", "tarot_syn"),
    "c_wheel_of_fortune": ("edition_seal", "prob_luck", "joker_gen_mod", "tarot_syn"),
    "c_strength": ("deck_fix", "rank_synergy", "tarot_syn"),
    "c_hanged_man": ("destroy_card", "deck_fix", "tarot_syn"),
    "c_death": ("copy", "deck_fix", "tarot_syn"),
    "c_temperance": ("econ", "joker_gen_mod", "tarot_syn"),
    "c_devil": ("enhance_card", "econ", "held_in_hand", "tarot_syn"),
    "c_tower": ("enhance_card", "chips", "tarot_syn"),
    "c_star": ("suit_synergy", "deck_fix", "tarot_syn"),
    "c_moon": ("suit_synergy", "deck_fix", "tarot_syn"),
    "c_sun": ("suit_synergy", "deck_fix", "tarot_syn"),
    "c_world": ("suit_synergy", "deck_fix", "tarot_syn"),
    "c_judgement": ("joker_gen_mod", "tarot_syn"),
    "c_emperor": ("consumable_gen", "tarot_syn"),
}

SPECTRAL_SPECS: dict[str, tuple[str, ...]] = {
    "c_familiar": ("destroy_card", "deck_fix", "enhance_card", "face_synergy", "spectral_syn"),
    "c_grim": ("destroy_card", "deck_fix", "enhance_card", "rank_synergy", "spectral_syn"),
    "c_incantation": ("destroy_card", "deck_fix", "enhance_card", "spectral_syn"),
    "c_talisman": ("edition_seal", "econ", "spectral_syn"),
    "c_aura": ("edition_seal", "chips", "mult", "xmult", "spectral_syn"),
    "c_wraith": ("joker_gen_mod", "econ", "spectral_syn"),
    "c_sigil": ("suit_synergy", "deck_fix", "spectral_syn"),
    "c_ouija": ("rank_synergy", "deck_fix", "hand_size", "spectral_syn"),
    "c_ectoplasm": ("edition_seal", "joker_gen_mod", "hand_size", "spectral_syn"),
    "c_immolate": ("destroy_card", "deck_fix", "econ", "spectral_syn"),
    "c_ankh": ("copy", "joker_gen_mod", "spectral_syn"),
    "c_deja_vu": ("edition_seal", "retrigger", "spectral_syn"),
    "c_hex": ("edition_seal", "xmult", "joker_gen_mod", "spectral_syn"),
    "c_trance": ("edition_seal", "planet_syn", "held_in_hand", "spectral_syn"),
    "c_medium": ("edition_seal", "tarot_syn", "on_discard", "spectral_syn"),
    "c_cryptid": ("copy", "deck_fix", "spectral_syn"),
    "c_soul": ("joker_gen_mod", "spectral_syn"),
    "c_black_hole": ("planet_syn", "hand_type_syn", "scaling", "spectral_syn"),
}

VOUCHER_SPECS: dict[str, tuple[int, tuple[str, ...]]] = {
    "v_overstock_norm": (1, ("on_shop",)), "v_overstock_plus": (2, ("on_shop",)),
    "v_clearance_sale": (1, ("econ", "on_shop")), "v_liquidation": (2, ("econ", "on_shop")),
    "v_hone": (1, ("edition_seal", "on_shop")), "v_glow_up": (2, ("edition_seal", "on_shop")),
    "v_reroll_surplus": (1, ("econ", "on_shop")), "v_reroll_glut": (2, ("econ", "on_shop")),
    "v_crystal_ball": (1, ("consumable_gen",)), "v_omen_globe": (2, ("spectral_syn", "on_shop")),
    "v_telescope": (1, ("planet_syn", "hand_type_syn")), "v_observatory": (2, ("planet_syn", "xmult", "hand_type_syn")),
    "v_grabber": (1, ("hands_discards",)), "v_nacho_tong": (2, ("hands_discards",)),
    "v_wasteful": (1, ("hands_discards",)), "v_recyclomancy": (2, ("hands_discards",)),
    "v_tarot_merchant": (1, ("tarot_syn", "on_shop")), "v_tarot_tycoon": (2, ("tarot_syn", "on_shop")),
    "v_planet_merchant": (1, ("planet_syn", "on_shop")), "v_planet_tycoon": (2, ("planet_syn", "on_shop")),
    "v_seed_money": (1, ("econ",)), "v_money_tree": (2, ("econ",)),
    "v_blank": (1, ("joker_gen_mod",)), "v_antimatter": (2, ("joker_gen_mod",)),
    "v_magic_trick": (1, ("deck_fix", "on_shop")), "v_illusion": (2, ("deck_fix", "enhance_card", "edition_seal", "on_shop")),
    "v_hieroglyph": (1, ("hands_discards", "boss_utility")), "v_petroglyph": (2, ("hands_discards", "boss_utility")),
    "v_directors_cut": (1, ("boss_utility", "econ")), "v_retcon": (2, ("boss_utility", "econ")),
    "v_paint_brush": (1, ("hand_size",)), "v_palette": (2, ("hand_size",)),
}

ENH_SPECS: dict[str, tuple[str, ...]] = {
    "m_bonus": ("chips", "enhance_card"),
    "m_mult": ("mult", "enhance_card"),
    "m_wild": ("suit_synergy", "enhance_card"),
    "m_glass": ("xmult", "destroy_card", "enhance_card", "prob_luck"),
    "m_steel": ("xmult", "held_in_hand", "enhance_card"),
    "m_stone": ("chips", "enhance_card"),
    "m_gold": ("econ", "held_in_hand", "enhance_card"),
    "m_lucky": ("econ", "mult", "prob_luck", "enhance_card"),
}


def build_center_spec_tensors(n_center: int = 300) -> dict[str, torch.Tensor]:
    """Builds deterministic `(n_center + 1, ...)` spec buffers for all center IDs."""
    rows = n_center + 1
    fam = torch.zeros(rows, dtype=torch.long)
    role_mh = torch.zeros(rows, N_ROLES, dtype=torch.float32)
    suit_r = torch.zeros(rows, dtype=torch.long)
    hand_r = torch.full((rows,), 12, dtype=torch.long)
    rank_r = torch.zeros(rows, dtype=torch.long)
    tier_r = torch.zeros(rows, dtype=torch.long)

    def _add_roles(row: int, roles: tuple[str, ...]) -> None:
        for rn in roles:
            role_mh[row, ROLE_IDX[rn]] = 1.0

    for key, idx in CENTER_MAP.items():
        row = idx + 1
        if row <= 0 or row >= rows:
            continue
        suit_r[row] = SUIT_REF.get(key, 0)
        rank_r[row] = RANK_REF.get(key, 0)

        if key.startswith("b_"):
            fam[row] = FAMILIES["deck"]
        elif key == "c_base":
            fam[row] = FAMILIES["base"]
        elif key.startswith("e_"):
            fam[row] = FAMILIES["edition"]
            _add_roles(row, ("edition_seal",))
            if key == "e_foil":
                _add_roles(row, ("chips",))
            elif key == "e_holo":
                _add_roles(row, ("mult",))
            elif key == "e_polychrome":
                _add_roles(row, ("xmult",))
            elif key == "e_negative":
                _add_roles(row, ("joker_gen_mod",))
        elif key.startswith("m_"):
            fam[row] = FAMILIES["enhancement"]
            _add_roles(row, ENH_SPECS.get(key, ("enhance_card",)))
        elif key.startswith("j_"):
            fam[row] = FAMILIES["joker"]
            if key in JOKER_SPECS:
                rarity, roles = JOKER_SPECS[key]
                tier_r[row] = rarity
                _add_roles(row, roles)
            if key in JOKER_HAND_REF:
                hand_r[row] = JOKER_HAND_REF[key]
        elif key in PLANET_HAND_REF:
            fam[row] = FAMILIES["planet"]
            hand_r[row] = PLANET_HAND_REF[key]
            _add_roles(row, ("planet_syn", "hand_type_syn", "scaling", "chips", "mult"))
        elif key in TAROT_SPECS:
            fam[row] = FAMILIES["tarot"]
            _add_roles(row, TAROT_SPECS[key])
        elif key in SPECTRAL_SPECS:
            fam[row] = FAMILIES["spectral"]
            _add_roles(row, SPECTRAL_SPECS[key])
        elif key.startswith("v_"):
            fam[row] = FAMILIES["voucher"]
            if key in VOUCHER_SPECS:
                tier, roles = VOUCHER_SPECS[key]
                tier_r[row] = tier
                _add_roles(row, roles)
        elif key.startswith("p_"):
            if key.startswith("p_arcana"):
                fam[row] = FAMILIES["pack_arcana"]
                _add_roles(row, ("tarot_syn", "on_shop"))
            elif key.startswith("p_celestial"):
                fam[row] = FAMILIES["pack_celestial"]
                _add_roles(row, ("planet_syn", "on_shop"))
            elif key.startswith("p_buffoon"):
                fam[row] = FAMILIES["pack_buffoon"]
                _add_roles(row, ("joker_gen_mod", "on_shop"))
            elif key.startswith("p_standard"):
                fam[row] = FAMILIES["pack_standard"]
                _add_roles(row, ("deck_fix", "on_shop"))
            elif key.startswith("p_spectral"):
                fam[row] = FAMILIES["pack_spectral"]
                _add_roles(row, ("spectral_syn", "on_shop"))
            tier_r[row] = 3 if "_mega_" in key else (2 if "_jumbo_" in key else 1)
        else:
            fam[row] = FAMILIES["other"]

    return {
        "family": fam,
        "role_mh": role_mh,
        "suit_ref": suit_r,
        "hand_ref": hand_r,
        "rank_ref": rank_r,
        "tier_ref": tier_r,
    }


class RoleMatEntityEncoder(nn.Module):
    """Declarative role-matrix entity encoder: `sum_r W_role_r @ concept_r + delta_id`.

    All concept embeddings, role projections, and per-ID residual `delta_id` are initialized
    at `std=0.02` (`ent_role_fix=True`). Keep all embeddings on `Adam(eps=1e-8, wd=0.0)`
    (`ent_delta_wd=0.0`).
    """

    def __init__(self, d: int, n_center: int = 300) -> None:
        super().__init__()
        self.d = int(d)
        self.n_center = int(n_center)
        specs = build_center_spec_tensors(self.n_center)
        self.register_buffer("family_ids", specs["family"], persistent=False)
        self.register_buffer("role_mh", specs["role_mh"], persistent=False)
        self.register_buffer("suit_ids", specs["suit_ref"], persistent=False)
        self.register_buffer("hand_ids", specs["hand_ref"], persistent=False)
        self.register_buffer("rank_ids", specs["rank_ref"], persistent=False)
        self.register_buffer("tier_ids", specs["tier_ref"], persistent=False)

        # Concept embeddings + role projection matrix (all 0.02-scaled -> ent_role_fix=True)
        self.family_emb = nn.Embedding(N_FAMILIES, d)
        self.role_mat = nn.Parameter(torch.empty(N_ROLES, d))
        self.suit_concept_emb = nn.Embedding(6, d)
        self.hand_concept_emb = nn.Embedding(13, d)
        self.rank_concept_emb = nn.Embedding(9, d)
        self.tier_emb = nn.Embedding(5, d)
        self.delta_id = nn.Embedding(self.n_center + 1, d)

        # Role projections (ent_role_fix: scaled cleanly to trunk std=0.02)
        self.w_family = nn.Linear(d, d, bias=False)
        self.w_role = nn.Linear(d, d, bias=False)
        self.w_suit = nn.Linear(d, d, bias=False)
        self.w_hand = nn.Linear(d, d, bias=False)
        self.w_rank = nn.Linear(d, d, bias=False)
        self.w_tier = nn.Linear(d, d, bias=False)

        self.reset_parameters()
        self._tbl_cache_key: tuple | None = None
        self._tbl_cache_val: torch.Tensor | None = None
        self.register_load_state_dict_post_hook(lambda mod, _incompatible: mod.invalidate_cache())

    def invalidate_cache(self) -> None:
        """Clears cached eval weight table (fused Adam mutates params without bumping `_version`)."""
        self._tbl_cache_key = None
        self._tbl_cache_val = None

    def train(self, mode: bool = True):
        self.invalidate_cache()
        return super().train(mode)

    def reset_parameters(self) -> None:
        for mod in (
            self.family_emb,
            self.suit_concept_emb,
            self.hand_concept_emb,
            self.rank_concept_emb,
            self.tier_emb,
            self.delta_id,
        ):
            nn.init.normal_(mod.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.role_mat, mean=0.0, std=0.02)
        # Scale linear role projections so sum of 6 concept terms (each std=0.02) stays near std=0.02
        proj_std = 1.0 / math.sqrt(self.d * 6.0)
        for lin in (self.w_family, self.w_role, self.w_suit, self.w_hand, self.w_rank, self.w_tier):
            nn.init.normal_(lin.weight, mean=0.0, std=proj_std)

    def weight_table(self, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Builds full `(N_CENTER + 1, d)` semantic table once per forward pass (version-safe eval cache)."""
        dt = dtype if dtype is not None else self.delta_id.weight.dtype
        if torch.is_grad_enabled():
            # Always clear eval cache on training forward passes so subsequent no_grad() rollouts/evals
            # recompute the live table even when fused Adam skips bumping param._version.
            self.invalidate_cache()
        else:
            key = (
                dt,
                self.delta_id.weight._version,
                self.role_mat._version,
                self.family_emb.weight._version,
                self.suit_concept_emb.weight._version,
                self.hand_concept_emb.weight._version,
                self.rank_concept_emb.weight._version,
                self.tier_emb.weight._version,
                self.w_family.weight._version,
                self.w_role.weight._version,
                self.w_suit.weight._version,
                self.w_hand.weight._version,
                self.w_rank.weight._version,
                self.w_tier.weight._version,
                self.delta_id.weight.device,
            )
            if self._tbl_cache_key == key and self._tbl_cache_val is not None:
                return self._tbl_cache_val
        rm = self.role_mh.to(dt)
        role_sum = torch.matmul(rm, self.role_mat.to(dt))
        # Normalize multi-hot role sum gently by sqrt(count) so high-role jokers stay well-scaled
        role_cnt = rm.sum(dim=-1, keepdim=True).clamp(min=1.0).sqrt()
        role_sum = role_sum / role_cnt
        spec_vec = (
            self.w_family(self.family_emb(self.family_ids).to(dt))
            + self.w_role(role_sum)
            + self.w_suit(self.suit_concept_emb(self.suit_ids).to(dt))
            + self.w_hand(self.hand_concept_emb(self.hand_ids).to(dt))
            + self.w_rank(self.rank_concept_emb(self.rank_ids).to(dt))
            + self.w_tier(self.tier_emb(self.tier_ids).to(dt))
        )
        out = spec_vec + self.delta_id.weight.to(dt)
        if not torch.is_grad_enabled():
            out = out.detach()
            self._tbl_cache_key = key
            self._tbl_cache_val = out
        return out

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        """Looks up semantic entity embeddings for integer center IDs `ids` (`0..N_CENTER`)."""
        return F.embedding(ids, self.weight_table())
