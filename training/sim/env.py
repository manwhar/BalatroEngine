"""Python wrapper over the vendored `antezero_sim` Rust simulator.

Credits: Ported and extended from `namecallfilter/antezero` (`agent/src/antezero_agent/env.py`),
adding `StartPool.add_state_json` and `BalatroEnv.load_state_json` / `state_json` for direct
state-dump injection from scraped `GameState` objects.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any, Sequence

import antezero_sim
import numpy as np


def _supports_kw(cls, kw: str) -> bool:
    try:
        return kw in inspect.signature(cls).parameters
    except (TypeError, ValueError):
        return False

IDS: dict[str, dict[str, int]] = json.loads(
    (Path(__file__).resolve().parent.parent / "models" / "ids.json").read_text(encoding="utf-8")
)

CARD_FEATURES: list[str] = [
    "present", "center_id", "rank", "suit", "edition", "seal", "debuff", "face_down", "selected",
    "cost", "sell_cost", "eternal", "perishable", "rental", "mult", "x_mult", "chips", "extra0",
    "extra1", "times_played", "unused20", "unused21",
    "joker_value", "joker_count", "is_face", "suit_spades", "suit_hearts", "suit_clubs", "suit_diamonds",
    "has_rank", "forced", "fib", "even", "odd", "hack", "idol_match", "mail_match", "ancient_match",
    "castle_match",
]

DECKS: list[str] = [
    "b_red", "b_blue", "b_yellow", "b_green", "b_black", "b_magic", "b_nebula", "b_ghost",
    "b_abandoned", "b_checkered", "b_zodiac", "b_painted", "b_anaglyph", "b_plasma", "b_erratic",
]

COUNT_NAMES: list[str] = [
    "hand", "jokers", "consumables", "shop", "vouchers", "boosters", "pack", "deck", "tags", "discard"
]
N_HAND: int = 24
HS_CTX: int = 32
MAX_COMBAT_ARMS: int = int(getattr(antezero_sim, "MAX_COMBAT_ARMS", 512))
COMBAT_ARM_F: int = int(getattr(antezero_sim, "COMBAT_ARM_F", 24))


def obs_layout():
    """Returns `(groups, obs_size)` from `antezero_sim.balatro_obs_layout()`."""
    return antezero_sim.balatro_obs_layout()


JOKER_KEYS: list[str] = list(antezero_sim.balatro_joker_keys())
JOKER_INDEX: dict[str, int] = {k: i for i, k in enumerate(JOKER_KEYS)}
VOUCHER_KEYS: list[str] = list(antezero_sim.balatro_voucher_keys())
HANDS: list[str] = list(antezero_sim.balatro_hands())
HAND_INDEX: dict[str, int] = {h: k for k, h in enumerate(HANDS)}

ROUND_CTX_FEATURES: list[str] = (
    ["last_score", "last_chips", "last_mult", "last_blind_share"]
    + [f"last_{h}" for h in HANDS]
    + [f"played_{h}" for h in HANDS]
    + [f"forbid_{h}" for h in HANDS]
    + ["chips_small", "chips_big", "chips_boss", "dollars_small", "dollars_big", "dollars_boss"]
    + [f"voucher_{v}" for v in VOUCHER_KEYS]
    + ["best_score"]
)

SEL_FEATURES: list[str] = (
    ["n_selected", "poker_hand", "level", "chips", "mult", "n_scoring", "boss_disallows", "chips_needed"]
    + [f"contains_{i}" for i in range(12)]
    + [f"scoring_{i}" for i in range(N_HAND)]
)

PLAY_HAND_ACTIONS: list[str] = ["PLAY_" + h.upper().replace(" ", "_") for h in HANDS if h != "High Card"]


def _action_names() -> list[str]:
    j_lim, c_lim, s_lim, v_lim, b_lim, p_lim = 20, 10, 8, 4, 4, 8
    names = ["PLAY", "DISCARD", "SELECT_BLIND", "SKIP_BLIND", "REROLL_BOSS", "CASH_OUT", "END_SHOP", "REROLL"]
    names += [f"BUY_{i}" for i in range(s_lim)] + [f"BUY_USE_{i}" for i in range(s_lim)]
    names += [f"REDEEM_{i}" for i in range(v_lim)] + [f"OPEN_{i}" for i in range(b_lim)] + [f"PICK_{i}" for i in range(p_lim)]
    names += ["SKIP_PACK"] + [f"SELL_JOKER_{i}" for i in range(j_lim)] + [f"SELL_CONS_{i}" for i in range(c_lim)]
    names += [f"USE_CONS_{i}" for i in range(c_lim)] + [f"JOKER_RIGHT_{i}" for i in range(j_lim - 1)]
    names += [f"JOKER_FRONT_{i}" for i in range(j_lim)] + [f"JOKER_BACK_{i}" for i in range(j_lim)]
    names += ["REORDER_JOKERS"] + PLAY_HAND_ACTIONS
    return names


ACTIONS: list[str] = _action_names()
ACTION_INDEX: dict[str, int] = {a: i for i, a in enumerate(ACTIONS)}
SEL_VERBS: list[str] = (
    ["PLAY", "DISCARD"]
    + [f"USE_CONS_{i}" for i in range(10)]
    + [f"PICK_{i}" for i in range(8)]
    + ["REORDER_JOKERS"]
    + PLAY_HAND_ACTIONS
)
N_SEL_VERBS: int = len(SEL_VERBS)


def split_obs(buf: np.ndarray, groups) -> dict[str, np.ndarray]:
    """Splits flat observation buffer `(..., 8282)` into named group views."""
    out: dict[str, np.ndarray] = {}
    for name, off, r, c in groups:
        arr = buf[..., off : off + r * c]
        out[name] = arr.reshape(buf.shape[:-1] + ((c,) if r == 1 else (r, c)))
    return out


class StartPool:
    """Mid-run states loaded from `.bal` scripts or `state_json` dumps for RL episode restarts."""

    def __init__(self) -> None:
        self._p = antezero_sim.StartPool()
        self._error = ""

    def __len__(self) -> int:
        return len(self._p)

    def error(self) -> str:
        return self._error

    def add(self, script: str, ks) -> int | np.ndarray:
        ks_list = [int(x) for x in ([ks] if isinstance(ks, int) else ks)]
        script = str(script)
        self._error = ""
        try:
            ids = list(self._p.add(script, ks_list))
        except ValueError as exc:
            self._error = str(exc)
            ids = []
            for k in ks_list:
                try:
                    ids.append(int(self._p.add(script, [k])[0]))
                except ValueError as exc1:
                    self._error = str(exc1)
                    ids.append(-1)
        return int(ids[0]) if isinstance(ks, int) else np.asarray(ids, dtype=np.int32)

    def add_state_json(self, state_json: str) -> int:
        """Loads a canonical `state_json` dump into this pool and returns its integer point ID."""
        self._error = ""
        return int(self._p.add_state_json(state_json))

    def state_json(self, point_id: int) -> str:
        return str(self._p.state_json(int(point_id)))

    def script(self, point_id: int) -> str:
        return str(self._p.script(int(point_id)))

    def deck_stats(self, point_id: int) -> dict[str, Any]:
        return dict(self._p.deck_stats(int(point_id)))

    def close(self) -> None:
        self._p = None


class BalatroEnv:
    """Single-instance wrapper around `antezero_sim.BalatroCoreEnv`."""

    def __init__(
        self,
        deck: str = "b_red",
        stake: int = 8,
        max_steps: int = 3000,
        reward_blind: float = 1.0,
        reward_win: float = 10.0,
        reward_lose: float = 0.0,
        reward_lose_partial: bool = True,
        record: bool = False,
        reward_win_log: bool = True,
        endless_ante: int = 16,
        reward_money: bool = False,
        money_per_reward: float = 15.0,
        reward_best_score: bool = False,
        reward_skip_deferred: bool = True,
        disable_softlocks: bool = True,
        obs_hide_face_down: bool = True,
        reward_chips: float = 0.0,
        reward_blue_seal: float = 0.0,
        step_cost: float = 0.0,
        toggle_cost: float = 0.0,
        reorder_mask: bool = False,
        reward_deckfix: float = 0.0,
        auto_cashout: bool = False,
        joker_filters: bool = False,
    ) -> None:
        assert deck in DECKS, f"unknown deck {deck!r}"
        self.deck, self.stake, self.max_steps = deck, int(stake), int(max_steps)
        self.groups, self.obs_size = obs_layout()
        self.actions = ACTIONS
        self.n_actions = len(self.actions)
        self.sel_verbs = SEL_VERBS
        core_kw: dict[str, Any] = {
            "deck": deck,
            "stake": int(stake),
            "max_steps": int(max_steps),
            "reward_blind": float(reward_blind),
            "reward_win": float(reward_win),
            "reward_win_log": bool(reward_win_log),
            "endless_ante": int(endless_ante),
            "reward_lose": float(reward_lose),
            "reward_lose_partial": bool(reward_lose_partial),
            "reward_money": bool(reward_money),
            "money_per_reward": float(money_per_reward),
            "reward_chips": float(reward_chips),
            "reward_blue_seal": float(reward_blue_seal),
            "reward_skip_deferred": bool(reward_skip_deferred),
            "step_cost": float(step_cost),
            "toggle_cost": float(toggle_cost),
            "disable_softlocks": bool(disable_softlocks),
            "obs_hide_face_down": bool(obs_hide_face_down),
            "record": bool(record),
        }
        if bool(reorder_mask):
            core_kw["reorder_mask"] = True
        elif _supports_kw(antezero_sim.BalatroCoreEnv, "reorder_mask"):
            core_kw["reorder_mask"] = False
        if bool(joker_filters) and _supports_kw(antezero_sim.BalatroCoreEnv, "joker_filters"):
            core_kw["joker_filters"] = True
        self._core = antezero_sim.BalatroCoreEnv(**core_kw)
        self._core.set_reward_best_score(bool(reward_best_score))
        self._core.set_reward_deckfix(float(reward_deckfix))
        self._buf = np.zeros(self.obs_size, dtype=np.float32)
        self._selbuf = np.zeros(len(SEL_FEATURES), dtype=np.float32)
        self._mask = np.zeros(self.n_actions, dtype=np.uint8)
        self._specs = np.zeros((len(self.sel_verbs), 3), dtype=np.int32)
        self._hctx = np.zeros(HS_CTX, dtype=np.int32)
        self._seed_counter = 0

    @property
    def obs_buffer(self) -> np.ndarray:
        return self._buf

    @property
    def full_obs(self) -> np.ndarray:
        """Returns concatenated 1-D vector `(8282 + 44 = 8326,)` expected by `Policy`."""
        return np.concatenate([self._buf, self._selbuf])

    def set_deck(self, deck: str, stake: int) -> None:
        self.deck, self.stake = deck, int(stake)
        self._core.set_deck(deck, int(stake))

    def set_start(self, pool: StartPool | None = None, i: int = -1, reseed: bool = True) -> None:
        self._core.set_start(pool._p if pool is not None else None, int(i) if pool is not None else -1, bool(reseed))

    def action_masks(self) -> np.ndarray:
        return self._mask.view(bool)

    def sel_specs(self) -> np.ndarray:
        return self._specs.copy()

    def hand_ctx(self) -> np.ndarray:
        return self._hctx.copy()

    def obs_dict(self) -> dict[str, np.ndarray]:
        d = split_obs(self._buf.copy(), self.groups)
        d["selection"] = self._selbuf.copy()
        return d

    def reset(self, seed: int | str | None = None, options: dict[str, Any] | None = None):
        if options and "seed_str" in options:
            self._core.reset_into(None, str(options["seed_str"]), self._buf, self._selbuf, self._mask, self._specs, self._hctx)
        elif isinstance(seed, str):
            self._core.reset_into(None, seed, self._buf, self._selbuf, self._mask, self._specs, self._hctx)
        else:
            if seed is None:
                seed = self._seed_counter
                self._seed_counter += 1
            self._core.reset_into(int(seed), None, self._buf, self._selbuf, self._mask, self._specs, self._hctx)
        return self.obs_dict(), {
            "action_mask": self.action_masks(),
            "sel_spec": self._specs.copy(),
            "hand_ctx": self._hctx.copy(),
        }

    def load_state_json(self, state_json: str, *, auto_advance: bool = False):
        """Loads a `state_json` dump directly into this env and returns `(obs_dict, info)`."""
        self._core.load_state_json(
            state_json,
            self._buf,
            self._selbuf,
            self._mask,
            self._specs,
            self._hctx,
            bool(auto_advance),
        )
        return self.obs_dict(), {
            "action_mask": self.action_masks(),
            "sel_spec": self._specs.copy(),
            "hand_ctx": self._hctx.copy(),
        }

    def state_json(self) -> str:
        return str(self._core.state_json())

    def write_obs(self) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Writes the current obs/masks into internal buffers without advancing the sim."""
        self._core.write_obs(self._buf, self._selbuf, self._mask, self._specs, self._hctx)
        return self.obs_dict(), {
            "action_mask": self.action_masks(),
            "sel_spec": self._specs.copy(),
            "hand_ctx": self._hctx.copy(),
        }

    def status(self) -> tuple[str, int, int, float, float, bool, bool]:
        """Returns `(state_name, ante, round, chips, blind_chips, run_won, is_terminal)`."""
        return tuple(self._core.status())  # type: ignore[return-value]

    def solve_combat(
        self,
        policy_action: int,
        policy_picks: Sequence[int] | None = None,
        *,
        full_combat: bool = True,
        weights: Sequence[float] | np.ndarray | None = None,
    ) -> tuple[int, tuple[int, ...], int] | None:
        """Runs Phase E1.5/E2 combat solver for this env given `policy_action` and optional picks/weights."""
        pk5: list[int] | None = None
        if policy_picks is not None:
            pk5 = [-1, -1, -1, -1, -1]
            for i, p in enumerate(policy_picks):
                if i >= 5:
                    break
                pk5[i] = int(p)
        w_list = None if weights is None else [float(x) for x in weights]
        if w_list is None:
            res = self._core.solve_combat(int(policy_action), pk5, bool(full_combat))
        else:
            res = self._core.solve_combat(int(policy_action), pk5, bool(full_combat), w_list)
        if res is None:
            return None
        act, picks, kind = res
        return int(act), tuple(int(p) for p in picks), int(kind)

    def clone_env(self, resample_seed: int | None = None) -> "BalatroEnv":
        """Returns a lightweight deep clone of this `BalatroEnv`, optionally resampling hidden state."""
        cloned = object.__new__(BalatroEnv)
        cloned.deck = self.deck
        cloned.stake = self.stake
        cloned.max_steps = self.max_steps
        cloned.groups = self.groups
        cloned.obs_size = self.obs_size
        cloned.actions = self.actions
        cloned.n_actions = self.n_actions
        cloned.sel_verbs = self.sel_verbs
        cloned._core = self._core.clone_env(int(resample_seed) if resample_seed is not None else None)
        cloned._buf = np.zeros(self.obs_size, dtype=np.float32)
        cloned._selbuf = np.zeros(len(SEL_FEATURES), dtype=np.float32)
        cloned._mask = np.zeros(self.n_actions, dtype=np.uint8)
        cloned._specs = np.zeros((len(self.sel_verbs), 3), dtype=np.int32)
        cloned._hctx = np.zeros(HS_CTX, dtype=np.int32)
        cloned._seed_counter = self._seed_counter
        return cloned

    def script(self) -> str:
        """Returns the recorded `.bal` action script (one native Lua action code per line) when `record=True`."""
        return str(self._core.script())

    def step(self, action):
        a, cards = action if isinstance(action, tuple) else (action, ())
        picks = [int(c) for c in cards if int(c) >= 0]
        info = dict(self._core.step_into(int(a), picks, self._buf, self._selbuf, self._mask, self._specs, self._hctx))
        info["action_mask"] = self.action_masks()
        info["sel_spec"] = self._specs.copy()
        info["hand_ctx"] = self._hctx.copy()
        for k in ("illegal", "won", "dead_end"):
            info[k] = bool(info[k])
        return self.obs_dict(), float(info["reward"]), bool(info["terminated"]), bool(info["truncated"]), info

    def deck_stats(self) -> dict[str, Any]:
        return dict(self._core.deck_stats())

    def close(self) -> None:
        self._core = None


def translate_action_to_lua_codes(
    state_json: str,
    action: int,
    picks: tuple[int, ...] | list[int] = (),
    *,
    disable_softlocks: bool = False,
) -> list[str]:
    """Translates a policy `(action, picks)` decision on a Balatro state dump into native Lua action codes.

    Uses `BalatroEnv(record=True)` to execute the exact same hand/joker reordering and
    action decomposition as RL training, returning the ordered list of `antezero_bridge` /
    `AZB.act_main` text codes (e.g. `["move_joker 2 0", "move_joker 1 0"]`,
    `["move_hand 3 1", "play 6"]`, `["cash_out"]`, `["use 0 0"]`). Raises `ValueError`
    if the action is illegal in the given state.
    """
    env = BalatroEnv(record=True, disable_softlocks=disable_softlocks)
    try:
        env.load_state_json(state_json, auto_advance=False)
        _, _, _, _, info = env.step((int(action), tuple(int(p) for p in picks if int(p) >= 0)))
        if info["illegal"]:
            raise ValueError(f"Illegal action {action} ({ACTIONS[action]}) with picks {picks}")
        lines = [ln.strip() for ln in env.script().splitlines() if ln.strip()]
        # Convert `.bal` script lines (`sim/src/balatro/script.rs`) into strict `Action::Display` /
        # `antezero_bridge` text codes (`play <mask>`, `discard <mask>`, `use <slot> <mask>`,
        # `buy_use <slot> <mask>`, `pick <slot> <mask>`, `sell_consumable <slot>`, `sort <0|1>`).
        codes: list[str] = []
        for ln in lines:
            if ln.startswith(("#", "reseed ", "endless", "forced_skip")):
                continue
            toks = ln.split()
            if not toks:
                continue
            op = toks[0]
            if op in ("play", "discard"):
                mask = 0
                for p in toks[1:]:
                    mask |= 1 << int(p)
                codes.append(f"{op} {mask}")
            elif op in ("use", "buy_use", "pick"):
                slot = int(toks[1])
                mask = 0
                for p in toks[2:]:
                    mask |= 1 << int(p)
                codes.append(f"{op} {slot} {mask}")
            elif op == "sell_cons":
                codes.append(f"sell_consumable {int(toks[1])}")
            elif op == "sort_rank":
                codes.append("sort 0")
            elif op == "sort_suit":
                codes.append("sort 1")
            else:
                codes.append(ln)
        return codes
    finally:
        env.close()


class BalatroVecEnv:
    """`num_envs` Rust simulators stepped in parallel with Rayon and auto-reset on episode end."""

    def __init__(
        self,
        n: int,
        deck: str = "b_red",
        stake: int = 8,
        max_steps: int = 3000,
        reward_blind: float = 1.0,
        reward_win: float = 10.0,
        reward_lose: float = 0.0,
        reward_lose_partial: bool = True,
        reward_win_log: bool = True,
        endless_ante: int = 16,
        reward_money: bool = False,
        money_per_reward: float = 15.0,
        reward_best_score: bool = False,
        reward_skip_deferred: bool = True,
        threads: int | None = None,
        seed_start: int = 0,
        disable_softlocks: bool = True,
        obs_hide_face_down: bool = True,
        reward_chips: float = 0.0,
        reward_blue_seal: float = 0.0,
        step_cost: float = 0.0,
        toggle_cost: float = 0.0,
        reorder_mask: bool = False,
        reward_deckfix: float = 0.0,
        auto_cashout: bool = False,
        joker_filters: bool = False,
    ) -> None:
        self.n = int(n)
        self.num_envs = self.n
        self.threads = int(threads or 16)
        self.groups, self.obs_size = obs_layout()
        self.actions = ACTIONS
        self.n_actions = len(self.actions)
        self.sel_verbs = SEL_VERBS
        vec_kw: dict[str, Any] = {
            "num_envs": self.n,
            "threads": self.threads,
            "deck": deck,
            "stake": int(stake),
            "max_steps": int(max_steps),
            "reward_blind": float(reward_blind),
            "reward_win": float(reward_win),
            "reward_win_log": bool(reward_win_log),
            "endless_ante": int(endless_ante),
            "reward_lose": float(reward_lose),
            "reward_lose_partial": bool(reward_lose_partial),
            "reward_money": bool(reward_money),
            "money_per_reward": float(money_per_reward),
            "reward_chips": float(reward_chips),
            "reward_blue_seal": float(reward_blue_seal),
            "reward_skip_deferred": bool(reward_skip_deferred),
            "step_cost": float(step_cost),
            "toggle_cost": float(toggle_cost),
            "disable_softlocks": bool(disable_softlocks),
            "obs_hide_face_down": bool(obs_hide_face_down),
            "record": False,
        }
        if bool(reorder_mask):
            vec_kw["reorder_mask"] = True
        elif _supports_kw(antezero_sim.BalatroCoreVecEnv, "reorder_mask"):
            vec_kw["reorder_mask"] = False
        if bool(auto_cashout) and _supports_kw(antezero_sim.BalatroCoreVecEnv, "auto_cashout"):
            vec_kw["auto_cashout"] = True
        if bool(joker_filters) and _supports_kw(antezero_sim.BalatroCoreVecEnv, "joker_filters"):
            vec_kw["joker_filters"] = True
        self._core = antezero_sim.BalatroCoreVecEnv(**vec_kw)
        self._core.set_reward_best_score(bool(reward_best_score))
        self._core.set_reward_deckfix(float(reward_deckfix))
        self._obs = np.zeros((self.n, self.obs_size), dtype=np.float32)
        self._sel = np.zeros((self.n, len(SEL_FEATURES)), dtype=np.float32)
        self._masks = np.zeros((self.n, self.n_actions), dtype=np.uint8)
        self._specs = np.zeros((self.n, len(self.sel_verbs), 3), dtype=np.int32)
        self._hctx = np.zeros((self.n, HS_CTX), dtype=np.int32)
        self._cards = np.full((self.n, 5), -1, dtype=np.int32)
        self._probe_obs: np.ndarray | None = None
        self._probe_sel: np.ndarray | None = None
        self._probe_term: np.ndarray | None = None
        self._probe_won: np.ndarray | None = None
        self.next_seed = int(seed_start)
        self.reset_seeds = np.zeros(self.n, dtype=np.uint64)
        self._seed_ar = np.arange(self.n, dtype=np.uint64)

    @property
    def obs_buffer(self) -> np.ndarray:
        return self._obs

    def set_deck(self, i: int, deck: str, stake: int) -> None:
        self._core.set_deck(int(i), deck, int(stake))

    def set_auto_cashout(self, on: bool) -> None:
        if hasattr(self._core, "set_auto_cashout"):
            self._core.set_auto_cashout(bool(on))

    def write_combat_arms(
        self,
        slot_indices: np.ndarray | Sequence[int] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Enumerates up to `MAX_COMBAT_ARMS` legal Play/Discard arms and features in Rust/Rayon."""
        sl = None if slot_indices is None else np.ascontiguousarray(slot_indices, dtype=np.int32)
        k = self.n if sl is None else int(sl.shape[0])
        masks = np.empty((k, MAX_COMBAT_ARMS), dtype=np.int32)
        is_disc = np.empty((k, MAX_COMBAT_ARMS), dtype=np.uint8)
        actions = np.empty((k, MAX_COMBAT_ARMS), dtype=np.int32)
        picks = np.empty((k, MAX_COMBAT_ARMS, 5), dtype=np.int32)
        feats = np.empty((k, MAX_COMBAT_ARMS, COMBAT_ARM_F), dtype=np.float32)
        valid = np.empty((k, MAX_COMBAT_ARMS), dtype=np.uint8)
        counts = np.empty(k, dtype=np.int32)
        if k > 0:
            self._core.write_combat_arms(masks, is_disc, actions, picks, feats, valid, counts, sl)
        return masks, is_disc.view(bool), actions, picks, feats, valid.view(bool), counts

    def set_start(self, i: int, pool: StartPool | None = None, k: int = -1, reseed: bool = True) -> None:
        self._core.set_start(int(i), pool._p if pool is not None else None, int(k) if pool is not None else -1, bool(reseed))

    def episode_start(self, i: int) -> int:
        return int(self._core.episode_start(int(i)))

    def _obs_dict(self) -> dict[str, np.ndarray]:
        obs = split_obs(self._obs, self.groups)
        obs["selection"] = self._sel
        return obs

    def _infos_now(self, infos: dict[str, Any]) -> dict[str, Any]:
        infos["action_mask"] = self._masks.view(bool)
        infos["sel_spec"] = self._specs
        infos["hand_ctx"] = self._hctx
        return infos

    def reset(self, seeds: np.ndarray | None = None):
        if seeds is None:
            seeds = np.arange(self.next_seed, self.next_seed + self.n, dtype=np.uint64)
            self.next_seed += self.n
        seeds = np.ascontiguousarray(seeds, dtype=np.uint64)
        self._core.reset_all(seeds, self._obs, self._sel, self._masks, self._specs, self._hctx)
        return self._obs_dict(), self._infos_now({})

    def step(self, actions, cards=None, reset_seeds=None):
        if isinstance(actions, tuple):
            actions, cards = actions
        a = np.ascontiguousarray(actions, dtype=np.int32)
        if reset_seeds is None:
            np.add(self._seed_ar, self.next_seed, out=self.reset_seeds)
            self.next_seed += self.n
        else:
            self.reset_seeds[:] = reset_seeds
        c = self._cards if cards is None else np.ascontiguousarray(cards, dtype=np.int32)
        infos = dict(
            self._core.step_all(
                a, c, self.reset_seeds, self._obs, self._sel, self._masks, self._specs, self._hctx
            )
        )
        infos = self._infos_now(infos)
        return (
            self._obs_dict(),
            infos["reward"].astype(np.float32),
            infos["terminated"].astype(bool),
            infos["truncated"].astype(bool),
            infos,
        )

    def close(self) -> None:
        self._core = None

    def load_from_envs(
        self,
        envs: list[BalatroEnv],
        resample_seeds: list[int | None],
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Overwrites leading `len(envs)` slots from `BalatroEnv` snapshots and resamples hidden state."""
        cores = [e._core for e in envs]
        seeds = [int(s) if s is not None else None for s in resample_seeds]
        self._core.load_from_envs(
            cores,
            seeds,
            self._obs,
            self._sel,
            self._masks,
            self._specs,
            self._hctx,
        )
        return self._obs_dict(), self._infos_now({})

    def load_slots(
        self,
        slot_indices: list[int] | Sequence[int],
        envs: list[BalatroEnv],
        resample_seeds: list[int | None],
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Selectively loads arbitrary `slot_indices` from `BalatroEnv` snapshots without disturbing other active slots."""
        idx_list = [int(i) for i in slot_indices]
        cores = [e._core for e in envs]
        seeds = [int(s) if s is not None else None for s in resample_seeds]
        self._core.load_slots(
            idx_list,
            cores,
            seeds,
            self._obs,
            self._sel,
            self._masks,
            self._specs,
            self._hctx,
        )
        return self._obs_dict(), self._infos_now({})

    def snapshot_slot(self, idx: int) -> BalatroEnv:
        """Returns a lightweight standalone `BalatroEnv` snapshot cloned directly from VecEnv slot `idx`."""
        core = self._core.snapshot_slot(int(idx))
        snap = object.__new__(BalatroEnv)
        snap.deck = "b_red"
        snap.stake = 8
        snap.max_steps = 3000
        snap.groups = self.groups
        snap.obs_size = self.obs_size
        snap.actions = self.actions
        snap.n_actions = self.n_actions
        snap.sel_verbs = self.sel_verbs
        snap._core = core
        snap._buf = np.zeros(self.obs_size, dtype=np.float32)
        snap._selbuf = np.zeros(len(SEL_FEATURES), dtype=np.float32)
        snap._mask = np.zeros(self.n_actions, dtype=np.uint8)
        snap._specs = np.zeros((len(self.sel_verbs), 3), dtype=np.int32)
        snap._hctx = np.zeros(HS_CTX, dtype=np.int32)
        snap._seed_counter = 0
        return snap

    def game_statuses(self) -> list[tuple[str, int, int, float, float, bool, bool]]:
        """Returns `(state_name, ante, round, chips, blind_chips, run_won, is_terminal)` per slot."""
        return [tuple(s) for s in self._core.game_statuses()]

    def apply_combat_solver(
        self,
        actions: np.ndarray,
        picks: np.ndarray,
        active_slots: np.ndarray | None = None,
        *,
        full_combat: bool = False,
        weights: np.ndarray | None = None,
        fast_guard: bool = False,
    ) -> tuple[int, int, int, int]:
        """Runs Phase E1.5/E2 Rust combat solver in parallel across slots, mutating `actions`/`picks` in place."""
        a = np.ascontiguousarray(actions, dtype=np.int32)
        p = np.ascontiguousarray(picks, dtype=np.int32)
        act_u8 = None if active_slots is None else np.ascontiguousarray(active_slots, dtype=np.uint8)
        w_f64 = None if weights is None else np.ascontiguousarray(weights, dtype=np.float64)
        counts = self._core.apply_combat_solver(a, p, act_u8, bool(full_combat), w_f64, bool(fast_guard))
        if a is not actions:
            actions[:] = a
        if p is not picks:
            picks[:] = p
        return int(counts[0]), int(counts[1]), int(counts[2]), int(counts[3])

    def probe_children(
        self,
        slot_indices: np.ndarray | Sequence[int],
        actions: np.ndarray | Sequence[int],
        picks: np.ndarray,
        resample_seeds: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Clones `slot_indices`, steps `(actions, picks)` in parallel without mutating live slots.

        Returns temporary buffer views `(obs, sel, term_u8, won_u8)` valid until the next `probe_children` call.
        """
        sl = np.ascontiguousarray(slot_indices, dtype=np.int32)
        act = np.ascontiguousarray(actions, dtype=np.int32)
        pk = np.ascontiguousarray(picks, dtype=np.int32)
        p = int(sl.shape[0])
        if p == 0:
            return (
                np.empty((0, self.obs_size), dtype=np.float32),
                np.empty((0, len(SEL_FEATURES)), dtype=np.float32),
                np.empty(0, dtype=bool),
                np.empty(0, dtype=bool),
            )
        if self._probe_obs is None or self._probe_obs.shape[0] < p:
            cap = max(p, 64)
            self._probe_obs = np.empty((cap, self.obs_size), dtype=np.float32)
            self._probe_sel = np.empty((cap, len(SEL_FEATURES)), dtype=np.float32)
            self._probe_term = np.empty(cap, dtype=np.uint8)
            self._probe_won = np.empty(cap, dtype=np.uint8)
        assert self._probe_sel is not None and self._probe_term is not None and self._probe_won is not None
        o_v = self._probe_obs[:p]
        s_v = self._probe_sel[:p]
        t_v = self._probe_term[:p]
        w_v = self._probe_won[:p]
        rs = None if resample_seeds is None else np.ascontiguousarray(resample_seeds, dtype=np.uint64)
        self._core.probe_children(sl, act, pk, o_v, s_v, t_v, w_v, rs)
        return o_v, s_v, t_v.view(bool), w_v.view(bool)


def env_kwargs(cfg: dict[str, Any]) -> dict[str, Any]:
    """Extracts standard environment constructor options from a config dict."""
    return {
        "max_steps": int(cfg.get("max_steps", 3000)),
        "endless_ante": int(cfg.get("endless_ante", 16)),
        "reorder_mask": bool(cfg.get("reorder_mask", False)),
        "disable_softlocks": bool(cfg.get("disable_softlocks", True)),
        "obs_hide_face_down": bool(cfg.get("obs_hide_face_down", True)),
        "reward_win_log": bool(cfg.get("win_log", True)),
        "reward_skip_deferred": bool(cfg.get("reward_skip_deferred", True)),
        "reward_money": cfg.get("reward_mode", "blinds") == "money",
        "money_per_reward": float(cfg.get("money_per_reward", 15.0)),
        "reward_best_score": cfg.get("reward_mode", "blinds") == "best_score",
        "reward_deckfix": float(cfg.get("reward_deckfix", 0.0)),
    }
