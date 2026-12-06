"""Vectorized rollout collector with pinned observation buffer and non-finite checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..sim.env import ACTION_INDEX, ACTIONS, BalatroVecEnv
from .curriculum import TaskCurriculum
from .rollout import RolloutBuffer

_REORDER_JOKERS_ID = ACTION_INDEX["REORDER_JOKERS"]
_DISCARD_ID = ACTION_INDEX["DISCARD"]
_REROLL_ID = ACTION_INDEX["REROLL"]
_END_SHOP_ID = ACTION_INDEX["END_SHOP"]
_SKIP_PACK_ID = ACTION_INDEX["SKIP_PACK"]

# Action category LUT: 0=other, 1=play, 2=discard, 3=jmove, 4=shop
_ACTION_CAT = np.zeros(len(ACTIONS), dtype=np.int32)
for _aid, _aname in enumerate(ACTIONS):
    if _aname == "PLAY" or _aname.startswith("PLAY_"):
        _ACTION_CAT[_aid] = 1
    elif _aid == _DISCARD_ID:
        _ACTION_CAT[_aid] = 2
    elif _aname.startswith(("JOKER_", "REORDER")):
        _ACTION_CAT[_aid] = 3
    elif _aname.startswith(("BUY", "REROLL", "END_SHOP", "REDEEM", "OPEN", "PICK", "SKIP_PACK")):
        _ACTION_CAT[_aid] = 4


class RolloutCollector:
    """Runs `T` vectorized env steps on-policy into `RolloutBuffer` with fresh random seeds."""

    def __init__(
        self,
        env: BalatroVecEnv,
        net,
        dev: torch.device,
        curriculum: TaskCurriculum,
        *,
        amp: bool = True,
        seed: int = 0,
        log_dir: Path | None = None,
        dynamic_reward_shaping: bool = False,
        reward_blind: float = 1.0,
        reward_win: float = 1.0,
        reward_lose: float = 0.0,
        toggle_cost: float = 0.0,
        unneeded_reorder_penalty: float = 0.0,
    ) -> None:
        self.env = env
        self.net = net
        self.dev = dev
        self.curriculum = curriculum
        self.amp = bool(amp and dev.type == "cuda")
        self.seed_rng = np.random.default_rng(int(seed) + 999_983)
        self.log_dir = log_dir
        self.dynamic_reward_shaping = bool(dynamic_reward_shaping)
        self.reward_blind = float(reward_blind)
        self.reward_win = float(reward_win)
        self.reward_lose = float(reward_lose)
        self.toggle_cost = float(toggle_cost)
        self.unneeded_reorder_penalty = float(unneeded_reorder_penalty)

        self.obs_pin: torch.Tensor | None = None
        self.sel_pin: torch.Tensor | None = None
        self.mask_pin: torch.Tensor | None = None
        self.spec_pin: torch.Tensor | None = None
        self.hctx_pin: torch.Tensor | None = None
        if dev.type == "cuda":
            self.obs_pin = torch.zeros(env._obs.shape, dtype=torch.float32, pin_memory=True)
            self.sel_pin = torch.zeros(env._sel.shape, dtype=torch.float32, pin_memory=True)
            self.mask_pin = torch.zeros(env._masks.shape, dtype=torch.uint8, pin_memory=True)
            self.spec_pin = torch.zeros(env._specs.shape, dtype=torch.int32, pin_memory=True)
            self.hctx_pin = torch.zeros(env._hctx.shape, dtype=torch.int32, pin_memory=True)
            env._obs = self.obs_pin.numpy()
            env._sel = self.sel_pin.numpy()
            env._masks = self.mask_pin.numpy()
            env._specs = self.spec_pin.numpy()
            env._hctx = self.hctx_pin.numpy()

        self.prev_round = np.zeros(env.n, dtype=np.int32)
        self.cur_ante = np.ones(env.n, dtype=np.int32)
        self.ep_won_seen = np.zeros(env.n, dtype=bool)
        self.ep_blinds = np.zeros(env.n, dtype=np.int32)
        self.ep_ret = np.zeros(env.n, dtype=np.float32)
        self.completed_blinds: list[int] = []
        self.completed_returns: list[float] = []
        self.o: dict[str, np.ndarray] = {}
        self.info: dict[str, Any] = {}
        self.inputs: tuple[Any, ...] = ()

    def _raise_nonfinite(self, buf: torch.Tensor | np.ndarray, update: int) -> None:
        arr = buf.detach().cpu().numpy() if isinstance(buf, torch.Tensor) else buf
        bad = ~np.isfinite(arr)
        rows = np.flatnonzero(bad.any(1))
        if self.log_dir is not None:
            rec = {
                "update": update,
                "envs": rows.tolist(),
                "cols": {int(r): np.flatnonzero(bad[r]).tolist()[:16] for r in rows},
            }
            with (self.log_dir / "nonfinite_obs.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        env_id = int(rows[0]) if rows.size > 0 else -1
        raise RuntimeError(f"Non-finite obs features at update {update}: env={env_id}")

    def _build_inputs(self, o: dict[str, np.ndarray], info: dict[str, Any]) -> tuple[Any, ...]:
        if self.obs_pin is not None:
            assert (
                self.sel_pin is not None
                and self.mask_pin is not None
                and self.spec_pin is not None
                and self.hctx_pin is not None
            )
            b = self.obs_pin.to(self.dev, non_blocking=True)
            sel = self.sel_pin.to(self.dev, non_blocking=True)
            mask = self.mask_pin.to(self.dev, non_blocking=True).bool()
            spec_t = self.spec_pin.to(self.dev, non_blocking=True).long()
            hctx_t = self.hctx_pin.to(self.dev, non_blocking=True)
        else:
            b = torch.from_numpy(self.env.obs_buffer).to(self.dev)
            sel = torch.from_numpy(o["selection"]).to(self.dev)
            mask = torch.from_numpy(info["action_mask"]).to(self.dev)
            spec_t = torch.from_numpy(info["sel_spec"]).to(self.dev).long()
            hctx_t = torch.from_numpy(info["hand_ctx"]).to(self.dev)
        x = torch.cat([b, sel], dim=1)
        return x, mask, spec_t, hctx_t, info["hand_ctx"]

    def reset(self) -> tuple[Any, ...]:
        self.curriculum.start()
        seeds = self.curriculum.random_seeds(self.seed_rng)
        self.o, self.info = self.env.reset(seeds=seeds)
        self.cur_ante[:] = np.array([m.start_ante for m in self.curriculum.cur], dtype=np.int32)
        self.curriculum.after_reset()
        self.prev_round.fill(0)
        self.ep_won_seen.fill(False)
        self.ep_blinds.fill(0)
        self.ep_ret.fill(0.0)
        self.inputs = self._build_inputs(self.o, self.info)
        if not bool(torch.isfinite(self.inputs[0]).all().item()):
            self._raise_nonfinite(self.env.obs_buffer, 0)
        return self.inputs

    @property
    def last_x(self) -> torch.Tensor:
        return self.inputs[0]

    def set_reward_blind(self, value: float) -> None:
        """Updates blind-beaten reward multiplier for dynamic shaped -> P(win) annealing."""
        self.reward_blind = float(value)

    def collect(self, buf: RolloutBuffer, T: int, update: int) -> dict[str, float]:
        model = self.net.model
        model.eval()
        x, mask, spec_t, hctx_t, hctx_np = self.inputs

        illegal = 0
        dead_ends = 0
        softlocks = 0
        reorder_unneeded = 0
        blinds_step = 0
        games = 0
        act_play = act_disc = act_shop = act_jmove = 0
        total_actions = 0

        self.completed_blinds.clear()
        self.completed_returns.clear()
        finite_ok = torch.tensor(True, device=self.dev)

        for t in range(T):
            finite_ok = finite_ok & torch.isfinite(x).all()
            a, lp, v, pk, sp, pm = model.act(
                x, mask, spec_t, hctx_t, hctx_np, amp=self.amp, pick_fn=self.net.pick_roll
            )
            is_pool_t = torch.from_numpy(self.curriculum.cur_is_pool_mask).to(self.dev, non_blocking=True)
            ante_t = torch.from_numpy(self.cur_ante).to(self.dev, non_blocking=True)
            buf.store_step(t, x, mask, a, lp, v, pk, sp, pm, is_pool_t, ante_t)

            apk = torch.cat([a[:, None], pk], dim=1).cpu().numpy()
            a_np = apk[:, 0]
            pk_np = np.ascontiguousarray(apk[:, 1:], dtype=np.int32)

            total_actions += len(a_np)
            cats = np.bincount(_ACTION_CAT[a_np], minlength=5)
            act_play += int(cats[1])
            act_disc += int(cats[2])
            act_jmove += int(cats[3])
            act_shop += int(cats[4])

            rseeds = self.curriculum.random_seeds(self.seed_rng)
            o, r, term, trunc, info = self.env.step(a_np, pk_np, reset_seeds=rseeds)
            done = term | trunc

            illegal += int(info["illegal"].sum())
            dead_ends += int(info["dead_end"].sum())
            softlocks += int(info["softlocks_avoided"].sum())
            if "reorder_unneeded" in info:
                reorder_unneeded += int(info["reorder_unneeded"].sum())
            # Ante-8 win fires once per run (either on terminal win or crossing Ante 8 into endless)
            now_won = (info["won"].astype(bool) | (info["ante"] > 8)) & (~self.ep_won_seen)
            if self.dynamic_reward_shaping:
                now_lost = done & (~info["won"].astype(bool)) & (~self.ep_won_seen)
                r = (
                    r * np.float32(self.reward_blind)
                    + now_won.astype(np.float32) * np.float32(self.reward_win)
                    + now_lost.astype(np.float32) * np.float32(self.reward_lose)
                ).astype(np.float32)
            if self.toggle_cost > 0.0:
                is_ro = (a_np == _REORDER_JOKERS_ID).astype(np.float32)
                r = (r - np.float32(self.toggle_cost) * is_ro).astype(np.float32)
            if self.unneeded_reorder_penalty > 0.0 and "reorder_unneeded" in info:
                r = (
                    r - np.float32(self.unneeded_reorder_penalty) * info["reorder_unneeded"].astype(np.float32)
                ).astype(np.float32)

            delta_b = np.maximum(0, info["round"] - self.prev_round)
            blinds_step += int(delta_b.sum())
            self.ep_blinds += delta_b
            self.ep_ret += r
            self.prev_round = np.where(done, 0, info["round"])

            done_idx = np.flatnonzero(done)
            for i in done_idx:
                won = bool(info["won"][i])
                end_ante = int(info["ante"][i])
                self.curriculum.game_over(i, won, end_ante)
                self.completed_blinds.append(int(self.ep_blinds[i]))
                self.completed_returns.append(float(self.ep_ret[i]))
                self.ep_blinds[i] = 0
                self.ep_ret[i] = 0.0
            buf.store_outcome(t, r, done)
            if buf.track_aux:
                done_win = done | now_won
                ante_up = ((~done) & (info["ante"] > self.cur_ante)) | now_won
                done_ante = done | ante_up
                dlr_f = info["dollars"].astype(np.float32)
                dlr_sym = np.sign(dlr_f) * np.log1p(np.abs(dlr_f))
                buf.store_aux(t, now_won, done_win, ante_up, done_ante, dlr_sym)
            self.ep_won_seen = np.where(done, False, self.ep_won_seen | now_won)

            games += len(done_idx)
            next_antes = np.maximum(1, info["ante"].astype(np.int32))
            for i in done_idx:
                next_antes[i] = self.curriculum.cur[i].start_ante
            self.cur_ante[:] = next_antes

            x, mask, spec_t, hctx_t, hctx_np = self.inputs = self._build_inputs(o, info)
            self.o, self.info = o, info

        if not bool((finite_ok & torch.isfinite(x).all()).item()):
            for t in range(T):
                if not bool(torch.isfinite(buf.x[t]).all().item()):
                    self._raise_nonfinite(buf.x[t], update)
            self._raise_nonfinite(self.env.obs_buffer, update)

        denom = max(1, total_actions)
        return {
            "illegal": float(illegal),
            "dead_ends": float(dead_ends),
            "softlocks": float(softlocks),
            "blinds": float(blinds_step),
            "games": float(games),
            "blinds_per_game": float(np.mean(self.completed_blinds)) if self.completed_blinds else float("nan"),
            "mean_ep_return": float(np.mean(self.completed_returns)) if self.completed_returns else float("nan"),
            "act_play_share": act_play / denom,
            "act_disc_share": act_disc / denom,
            "act_shop_share": act_shop / denom,
            "act_jmove_share": act_jmove / denom,
            "reorder_unneeded_share": reorder_unneeded / denom,
        }
