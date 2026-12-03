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
    ) -> None:
        self.env = env
        self.net = net
        self.dev = dev
        self.curriculum = curriculum
        self.amp = bool(amp and dev.type == "cuda")
        self.seed_rng = np.random.default_rng(int(seed) + 999_983)
        self.log_dir = log_dir

        self.obs_pin: torch.Tensor | None = None
        if dev.type == "cuda":
            self.obs_pin = torch.zeros(env.obs_buffer.shape, dtype=torch.float32, pin_memory=True)
            env._obs = self.obs_pin.numpy()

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

    def _build_inputs(self, o: dict[str, np.ndarray], info: dict[str, Any], update: int) -> tuple[Any, ...]:
        buf = self.env.obs_buffer
        if not np.isfinite(buf).all():
            bad = ~np.isfinite(buf)
            rows = np.flatnonzero(bad.any(1))
            if self.log_dir is not None:
                rec = {
                    "update": update,
                    "envs": rows.tolist(),
                    "cols": {int(r): np.flatnonzero(bad[r]).tolist()[:16] for r in rows},
                }
                with (self.log_dir / "nonfinite_obs.jsonl").open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
            raise RuntimeError(f"Non-finite obs features at update {update}: env={int(rows[0])}")

        b = (self.obs_pin if self.obs_pin is not None else torch.from_numpy(buf)).to(self.dev, non_blocking=True)
        sel = torch.from_numpy(o["selection"]).to(self.dev, non_blocking=True)
        x = torch.cat([b, sel], dim=1)
        mask = torch.from_numpy(info["action_mask"]).to(self.dev, non_blocking=True)
        spec_t = torch.from_numpy(info["sel_spec"]).to(self.dev, non_blocking=True).long()
        hctx_t = torch.from_numpy(info["hand_ctx"]).to(self.dev, non_blocking=True)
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
        self.inputs = self._build_inputs(self.o, self.info, 0)
        return self.inputs

    @property
    def last_x(self) -> torch.Tensor:
        return self.inputs[0]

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

        for t in range(T):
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
            for aid in a_np.tolist():
                aname = ACTIONS[aid]
                if aname == "PLAY" or aname.startswith("PLAY_"):
                    act_play += 1
                elif aid == _DISCARD_ID:
                    act_disc += 1
                elif aname.startswith(("JOKER_", "REORDER")):
                    act_jmove += 1
                elif aname.startswith(("BUY", "REROLL", "END_SHOP", "REDEEM", "OPEN", "PICK", "SKIP_PACK")):
                    act_shop += 1

            rseeds = self.curriculum.random_seeds(self.seed_rng)
            o, r, term, trunc, info = self.env.step(a_np, pk_np, reset_seeds=rseeds)
            done = term | trunc

            illegal += int(info["illegal"].sum())
            dead_ends += int(info["dead_end"].sum())
            softlocks += int(info["softlocks_avoided"].sum())
            if "reorder_unneeded" in info:
                reorder_unneeded += int(info["reorder_unneeded"].sum())
            delta_b = np.maximum(0, info["round"] - self.prev_round)
            blinds_step += int(delta_b.sum())
            self.ep_blinds += delta_b
            self.ep_ret += r
            self.prev_round = np.where(done, 0, info["round"])

            for i in np.flatnonzero(done):
                won = bool(info["won"][i])
                end_ante = int(info["ante"][i])
                self.curriculum.game_over(i, won, end_ante)
                self.completed_blinds.append(int(self.ep_blinds[i]))
                self.completed_returns.append(float(self.ep_ret[i]))
                self.ep_blinds[i] = 0
                self.ep_ret[i] = 0.0
            buf.store_outcome(t, r, done)
            if buf.track_aux:
                # Ante-8 win fires once per run (either on terminal win or crossing Ante 8 into endless)
                now_won = (info["won"].astype(bool) | (info["ante"] > 8)) & (~self.ep_won_seen)
                done_win = done | now_won
                ante_up = ((~done) & (info["ante"] > self.cur_ante)) | now_won
                done_ante = done | ante_up
                dlr_f = info["dollars"].astype(np.float32)
                dlr_sym = np.sign(dlr_f) * np.log1p(np.abs(dlr_f))
                buf.store_aux(t, now_won, done_win, ante_up, done_ante, dlr_sym)
                self.ep_won_seen = np.where(done, False, self.ep_won_seen | now_won)
            else:
                self.ep_won_seen = np.where(done, False, self.ep_won_seen)

            games += int(done.sum())
            next_antes = np.maximum(1, info["ante"].astype(np.int32))
            for i in np.flatnonzero(done):
                next_antes[i] = self.curriculum.cur[i].start_ante
            self.cur_ante[:] = next_antes

            x, mask, spec_t, hctx_t, hctx_np = self.inputs = self._build_inputs(o, info, update)
            self.o, self.info = o, info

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
