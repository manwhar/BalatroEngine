"""Vectorized rollout collector with pinned observation buffer and non-finite checks."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..models.tactical import PLAY_HAND_ACTION_NAMES
from ..sim.env import ACTION_INDEX, ACTIONS, BalatroVecEnv, IDS
from .curriculum import TaskCurriculum
from .rollout import RolloutBuffer

_REORDER_JOKERS_ID = ACTION_INDEX["REORDER_JOKERS"]
_DISCARD_ID = ACTION_INDEX["DISCARD"]
_REROLL_ID = ACTION_INDEX["REROLL"]
_END_SHOP_ID = ACTION_INDEX["END_SHOP"]
_SKIP_PACK_ID = ACTION_INDEX["SKIP_PACK"]
_PLAY_ID = ACTION_INDEX["PLAY"]
_SELECT_BLIND_ID = ACTION_INDEX["SELECT_BLIND"]
_SKIP_BLIND_ID = ACTION_INDEX["SKIP_BLIND"]
_PLAY_HAND_IDS: tuple[int, ...] = tuple(ACTION_INDEX[n] for n in PLAY_HAND_ACTION_NAMES)
_DNA_CID: int = int(IDS["center"]["j_dna"]) + 1
_SIXTH_CID: int = int(IDS["center"]["j_sixth_sense"]) + 1
_STONE_CID: int = int(IDS["center"]["m_stone"]) + 1
_BP_CID: int = int(IDS["center"]["j_blueprint"]) + 1
_BS_CID: int = int(IDS["center"]["j_brainstorm"]) + 1
_DOUBLE_TAG_ID: int = int(IDS["tag"]["tag_double"]) + 1
_STRONG_SKIP_TAG_IDS: frozenset[int] = frozenset(
    int(IDS["tag"][k]) + 1
    for k in (
        "tag_investment",
        "tag_voucher",
        "tag_negative",
        "tag_coupon",
        "tag_d_six",
        "tag_orbital",
        "tag_rare",
        "tag_polychrome",
        "tag_holo",
        "tag_foil",
        "tag_double",
        "tag_economy",
    )
    if k in IDS.get("tag", {})
)

# Action category LUT: 0=other, 1=play, 2=discard, 3=jmove, 4=shop, 5=jfilter (per-collector copy when joker_filters=True)
_JOKER_FRONT_IDS = np.array(
    [i for i, a in enumerate(ACTIONS) if a.startswith("JOKER_FRONT_")], dtype=np.int32
)
_MECH_BIT_CAPS = np.array([5, 5, 5, 5, 3], dtype=np.int32)  # DNA, RedCard, Ceremonial, Trading, SixthSense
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


def _apply_mech_bonus(
    r: np.ndarray,
    mech_flags: np.ndarray | None,
    ep_mech_counts: np.ndarray,
    ep_mech_bonus: np.ndarray,
    coef: float,
    ep_cap: float,
    bit_totals: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Adds strictly-capped mechanic bonuses after `dyn_reward` and tracks raw per-bit trigger totals."""
    if mech_flags is None:
        return r, 0.0
    flags = np.asarray(mech_flags, dtype=np.uint8)
    if not flags.any():
        return r, 0.0
    added_sum = 0.0
    do_pay = coef > 0.0 and ep_cap > 0.0
    coef_f = np.float32(coef)
    cap_f = np.float32(ep_cap)
    for b in range(5):
        fired = ((flags >> b) & 1) != 0
        if not fired.any():
            continue
        bit_totals[b] += int(fired.sum())
        if do_pay:
            elig = fired & (ep_mech_counts[:, b] < _MECH_BIT_CAPS[b])
            if elig.any():
                rem = np.maximum(np.float32(0.0), cap_f - ep_mech_bonus)
                add = np.where(elig, np.minimum(coef_f, rem), np.float32(0.0))
                paid = add > 0.0
                if paid.any():
                    r = (r + add).astype(np.float32)
                    ep_mech_bonus += add
                    ep_mech_counts[paid, b] += 1
                    added_sum += float(add.sum())
    return r, added_sum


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
        lethal_generic_play_penalty: float = 0.0,
        skip_explore_prob: float = 0.0,
        mech_bonus_coef: float = 0.0,
        mech_bonus_ep_cap: float = 0.03,
        combat_solver: bool = False,
        full_combat: bool = False,
        combat_weights_estimator=None,
        mask_solver_actor: bool = True,
        fast_guard: bool = False,
        macro_temp: float = 1.0,
        crn_dapo: bool = False,
        dapo_drop_zero_frac: float = 0.0,
    ) -> None:
        del fast_guard, macro_temp, crn_dapo, dapo_drop_zero_frac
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
        self.lethal_generic_play_penalty = float(lethal_generic_play_penalty)
        self.skip_explore_prob = float(skip_explore_prob)
        self.mech_bonus_coef = float(mech_bonus_coef)
        self.mech_bonus_ep_cap = float(mech_bonus_ep_cap)
        self.combat_solver = bool(combat_solver)
        self.full_combat = bool(full_combat)
        self.combat_weights_estimator = combat_weights_estimator
        self.mask_solver_actor = bool(mask_solver_actor)
        self._action_cat = _ACTION_CAT.copy()
        if bool(getattr(net.model, "joker_filters", False)):
            self._action_cat[_JOKER_FRONT_IDS] = 5
        self._gmap: dict[str, tuple[int, int, int]] = dict(getattr(net.model, "g", {}))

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
        self.ep_mech_bonus = np.zeros(env.n, dtype=np.float32)
        self.ep_mech_counts = np.zeros((env.n, 5), dtype=np.int32)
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
        self.ep_mech_bonus.fill(0.0)
        self.ep_mech_counts.fill(0)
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

    def set_mech_bonus(self, value: float) -> None:
        """Updates temporary annealed mechanic shaping bonus coefficient."""
        self.mech_bonus_coef = float(value)

    def collect(self, buf: RolloutBuffer, T: int, update: int) -> dict[str, float]:
        model = self.net.model
        model.eval()
        x, mask, spec_t, hctx_t, hctx_np = self.inputs

        illegal = 0
        dead_ends = 0
        softlocks = 0
        reorder_unneeded = 0
        lethal_generic_misses = 0
        skip_blinds = 0
        skip_opps = 0
        blinds_step = 0
        games = 0
        act_play = act_disc = act_shop = act_jmove = act_jfilter = 0
        total_actions = 0
        solver_overrides = 0
        actor_active_steps = 0
        mech_bit_totals = np.zeros(5, dtype=np.int64)
        mech_bonus_sum = 0.0

        self.completed_blinds.clear()
        self.completed_returns.clear()
        if self.combat_weights_estimator is not None:
            self.combat_weights_estimator.invalidate(None)
        finite_ok = torch.tensor(True, device=self.dev)
        gmap = self._gmap
        tc_off = gmap["tactical_ctx"][0] if "tactical_ctx" in gmap else -1
        pp_info = gmap.get("play_preview")
        sc_off = gmap["scalars"][0] if "scalars" in gmap else -1
        bt_off = gmap["blind_tags"][0] if "blind_tags" in gmap else -1
        jk_info = gmap.get("jokers")
        hd_info = gmap.get("hand")
        tags_info = gmap.get("tags")

        prn = getattr(self.net, "pick_roll_nomask", None)
        for t in range(T):
            a, lp, v, pk, sp, pm = model.act(
                x, mask, spec_t, hctx_t, hctx_np, amp=self.amp, pick_fn=self.net.pick_roll, pick_roll_nomask=prn
            )

            # Optional tag-targeted SKIP_BLIND exploration on Ante 1-3 strong tags (and Ante 4-7 with Double Tags)
            pre_mask_np = self.info["action_mask"]
            pre_obs_np = self.env.obs_buffer
            has_bp_bs = None
            if self.toggle_cost > 0.0 and jk_info is not None:
                jk_off, jk_r, jk_c = jk_info
                j_blk = pre_obs_np[:, jk_off : jk_off + jk_r * jk_c].reshape(len(pre_obs_np), jk_r, jk_c)
                j_cids = np.rint(j_blk[:, :, 1]).astype(np.int32)
                j_alive = (j_blk[:, :, 0] > 0.5) & (j_blk[:, :, 6] < 0.5)
                has_bp_bs = (j_alive & ((j_cids == _BP_CID) | (j_cids == _BS_CID))).any(axis=1)

            behav_lp = lp
            bs_can_skip = pre_mask_np[:, _SKIP_BLIND_ID] & pre_mask_np[:, _SELECT_BLIND_ID]
            if bs_can_skip.any():
                skip_opps += int(bs_can_skip.sum())
                if self.skip_explore_prob > 0.0 and bt_off >= 0 and sc_off >= 0:
                    a_cpu = a.detach().cpu().numpy()
                    elig_rows: list[int] = []
                    for i in np.flatnonzero(bs_can_skip):
                        aid_i = int(a_cpu[i])
                        ante_i = int(self.cur_ante[i])
                        if aid_i not in (_SELECT_BLIND_ID, _SKIP_BLIND_ID) or ante_i > 7:
                            continue
                        if ante_i > 3:
                            if tags_info is None:
                                continue
                            tg_off, tg_r, tg_c = tags_info
                            t_blk = pre_obs_np[i, tg_off : tg_off + tg_r * tg_c].reshape(tg_r, tg_c)
                            if not (np.rint(t_blk[:, 0]).astype(np.int32) == _DOUBLE_TAG_ID).any():
                                continue
                        on_deck = int(round(float(pre_obs_np[i, sc_off + 26])))
                        tag_id = (
                            int(round(float(pre_obs_np[i, bt_off])))
                            if on_deck == 1
                            else (int(round(float(pre_obs_np[i, bt_off + 1]))) if on_deck == 2 else 0)
                        )
                        if tag_id in _STRONG_SKIP_TAG_IDS:
                            elig_rows.append(int(i))
                    if elig_rows:
                        idx_t = torch.tensor(elig_rows, device=self.dev, dtype=torch.long)
                        raw_m = getattr(model, "_orig_mod", model)
                        with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=self.amp):
                            fl_logits, _, _, fl_glob, _, _ = raw_m(x.index_select(0, idx_t), extra=True)
                            fl_lp_all, _ = raw_m.action_dist(fl_logits, fl_glob, mask.index_select(0, idx_t))
                        skip_lps = fl_lp_all[:, _SKIP_BLIND_ID]
                        sel_lps = fl_lp_all[:, _SELECT_BLIND_ID]
                        safe_mask = skip_lps >= -6.5
                        if bool(safe_mask.any().item()):
                            behav_lp = lp.clone()
                            q = min(1.0 - 1e-6, max(1e-6, float(self.skip_explore_prob)))
                            log_q = math.log(q)
                            log_1mq = math.log1p(-q)
                            safe_pos = np.flatnonzero(safe_mask.detach().cpu().numpy())
                            mu_skip = torch.logaddexp(skip_lps[safe_mask].float(), sel_lps[safe_mask].float() + log_q)
                            mu_sel = sel_lps[safe_mask].float() + log_1mq
                            safe_skip = skip_lps[safe_mask]

                            flip_rows: list[int] = []
                            flip_pos: list[int] = []
                            keep_sel_rows: list[int] = []
                            keep_sel_pos: list[int] = []
                            keep_skip_rows: list[int] = []
                            keep_skip_pos: list[int] = []
                            for k_pos, orig_k in enumerate(safe_pos):
                                env_i = elig_rows[int(orig_k)]
                                if int(a_cpu[env_i]) == _SELECT_BLIND_ID:
                                    if float(self.seed_rng.random()) < q:
                                        flip_rows.append(env_i)
                                        flip_pos.append(k_pos)
                                    else:
                                        keep_sel_rows.append(env_i)
                                        keep_sel_pos.append(k_pos)
                                else:
                                    keep_skip_rows.append(env_i)
                                    keep_skip_pos.append(k_pos)

                            if flip_rows:
                                f_idx = torch.tensor(flip_rows, device=self.dev, dtype=torch.long)
                                f_pos = torch.tensor(flip_pos, device=self.dev, dtype=torch.long)
                                a[f_idx] = _SKIP_BLIND_ID
                                pk[f_idx] = -1
                                lp[f_idx] = safe_skip[f_pos].to(lp.dtype)
                                behav_lp[f_idx] = mu_skip[f_pos].to(lp.dtype)
                            if keep_sel_rows:
                                ks_idx = torch.tensor(keep_sel_rows, device=self.dev, dtype=torch.long)
                                ks_pos = torch.tensor(keep_sel_pos, device=self.dev, dtype=torch.long)
                                behav_lp[ks_idx] = mu_sel[ks_pos].to(lp.dtype)
                            if keep_skip_rows:
                                ksk_idx = torch.tensor(keep_skip_rows, device=self.dev, dtype=torch.long)
                                ksk_pos = torch.tensor(keep_skip_pos, device=self.dev, dtype=torch.long)
                                behav_lp[ksk_idx] = mu_skip[ksk_pos].to(lp.dtype)

            apk = torch.cat([a[:, None], pk], dim=1).cpu().numpy()
            a_np = apk[:, 0]
            pk_np = np.ascontiguousarray(apk[:, 1:], dtype=np.int32)
            if self.combat_solver:
                exec_a_np = np.ascontiguousarray(a_np, dtype=np.int32)
                exec_pk_np = pk_np.copy()
                actor_mask_np = np.ones(len(a_np), dtype=bool)
                w_np = (
                    self.combat_weights_estimator.get_weights(pre_obs_np, self.o["selection"], x)
                    if self.combat_weights_estimator is not None
                    else None
                )
                self.env.apply_combat_solver(
                    exec_a_np,
                    exec_pk_np,
                    None,
                    full_combat=self.full_combat,
                    weights=w_np,
                )
                overrode = (exec_a_np != a_np) | np.any(exec_pk_np != pk_np, axis=1)
                solver_overrides += int(overrode.sum())
                if self.mask_solver_actor:
                    if self.full_combat:
                        st_sel = (pre_obs_np[:, sc_off + 1] > 0.5) if sc_off >= 0 else np.zeros(len(a_np), dtype=bool)
                        is_combat_act = (_ACTION_CAT[a_np] == 1) | (_ACTION_CAT[a_np] == 2) | (_ACTION_CAT[a_np] == 3)
                        actor_mask_np = (~overrode) & (~(st_sel & is_combat_act))
                    else:
                        actor_mask_np = ~overrode
                actor_active_steps += int(actor_mask_np.sum())
                am_t = torch.from_numpy(actor_mask_np).to(self.dev, non_blocking=True)
            else:
                exec_a_np = np.ascontiguousarray(a_np, dtype=np.int32)
                exec_pk_np = pk_np
                actor_active_steps += len(a_np)
                am_t = None

            buf.store_step(
                t, x, mask, a, lp, v, pk, sp, pm,
                self.curriculum.cur_is_pool_mask, self.cur_ante,
                behav_lp=behav_lp, actor_mask=am_t,
            )

            if bs_can_skip.any():
                skip_blinds += int((exec_a_np == _SKIP_BLIND_ID).sum())

            # Detect generic ACT_PLAY when Rust guarantees a legal declared lethal PLAY_* (exempt Hand-1 DNA/Sixth Sense)
            lethal_pen_mask: np.ndarray | None = None
            if self.lethal_generic_play_penalty > 0.0 and tc_off >= 0 and pp_info is not None:
                suspect = (a_np == _PLAY_ID) & (pre_obs_np[:, tc_off] > 0.5)
                if suspect.any():
                    pp_off, pp_r, pp_c = pp_info
                    lethal_pen_mask = np.zeros(len(a_np), dtype=np.float32)
                    for i in np.flatnonzero(suspect):
                        row = pre_obs_np[i]
                        # Check Hand-1 DNA / Sixth Sense exemption
                        exempt = False
                        if sc_off >= 0 and jk_info is not None and float(row[sc_off + 34]) <= 0.5:
                            jk_off, jk_r, jk_c = jk_info
                            jmat = row[jk_off : jk_off + jk_r * jk_c].reshape(jk_r, jk_c)
                            cids = {int(round(float(jr[1]))) for jr in jmat if jr[0] > 0.5 and jr[6] < 0.5}
                            if _DNA_CID in cids:
                                exempt = True
                            elif _SIXTH_CID in cids and hd_info is not None:
                                hd_off, hd_r, hd_c = hd_info
                                hmat = row[hd_off : hd_off + hd_r * hd_c].reshape(hd_r, hd_c)
                                for hr in hmat:
                                    if hr[0] > 0.5 and hr[6] < 0.5 and hr[7] < 0.5 and int(round(float(hr[1]))) != _STONE_CID and int(round(float(hr[2]))) == 6:
                                        exempt = True
                                        break
                        if exempt:
                            continue
                        pp = row[pp_off : pp_off + pp_r * pp_c].reshape(pp_r, pp_c)
                        has_decl_lethal = any(
                            pp[ht, 3] > 0.5 and bool(pre_mask_np[i, _PLAY_HAND_IDS[ht]]) for ht in range(12)
                        )
                        if has_decl_lethal:
                            lethal_pen_mask[i] = 1.0
                            lethal_generic_misses += 1

            total_actions += len(exec_a_np)
            cats = np.bincount(self._action_cat[exec_a_np], minlength=6)
            act_play += int(cats[1])
            act_disc += int(cats[2])
            act_jmove += int(cats[3])
            act_shop += int(cats[4])
            act_jfilter += int(cats[5])

            rseeds = self.curriculum.random_seeds(self.seed_rng)
            o, r, term, trunc, info = self.env.step(exec_a_np, exec_pk_np, reset_seeds=rseeds)
            done = term | trunc
            if self.combat_weights_estimator is not None and done.any():
                self.combat_weights_estimator.invalidate(done)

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
                is_ro = (a_np == _REORDER_JOKERS_ID)
                if "reorder_unneeded" in info and has_bp_bs is not None:
                    ro_unneeded = info["reorder_unneeded"].astype(bool)
                    # Exempt genuine (moved & meaningful) Blueprint/Brainstorm swaps from toggle_cost
                    charge_ro = is_ro & (~(has_bp_bs & (~ro_unneeded)))
                else:
                    charge_ro = is_ro
                r = (r - np.float32(self.toggle_cost) * charge_ro.astype(np.float32)).astype(np.float32)
            if self.unneeded_reorder_penalty > 0.0 and "reorder_unneeded" in info:
                r = (
                    r - np.float32(self.unneeded_reorder_penalty) * info["reorder_unneeded"].astype(np.float32)
                ).astype(np.float32)
            if lethal_pen_mask is not None:
                r = (r - np.float32(self.lethal_generic_play_penalty) * lethal_pen_mask).astype(np.float32)
            r, mb_add = _apply_mech_bonus(
                r,
                info.get("mech_flags"),
                self.ep_mech_counts,
                self.ep_mech_bonus,
                self.mech_bonus_coef,
                self.mech_bonus_ep_cap,
                mech_bit_totals,
            )
            mech_bonus_sum += mb_add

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
                self.ep_mech_bonus[i] = 0.0
                self.ep_mech_counts[i, :] = 0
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

        buf.flush_outcomes_to_gpu()
        # Single end-of-rollout non-finite check (avoids 64 GPU->CPU syncs inside the inner loop).
        if not bool((torch.isfinite(buf.x).all() & torch.isfinite(x).all()).item()):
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
            "act_jfilter_share": act_jfilter / denom,
            "reorder_unneeded_share": reorder_unneeded / denom,
            "lethal_generic_misses": float(lethal_generic_misses),
            "skip_rate": float(skip_blinds / skip_opps) if skip_opps > 0 else 0.0,
            "solver_override_share": float(solver_overrides / denom),
            "actor_active_share": float(actor_active_steps / denom),
            "mech_bonus_mean": float(mech_bonus_sum / denom),
            "mech_dna": float(mech_bit_totals[0]),
            "mech_rc": float(mech_bit_totals[1]),
            "mech_dag": float(mech_bit_totals[2]),
            "mech_trd": float(mech_bit_totals[3]),
            "mech_six": float(mech_bit_totals[4]),
        }


class DoubleBufferedRolloutCollector:
    """Overlaps CPU Rust `env.step()` on half A with GPU `model.act()` on half B (100% exact on-policy).

    Uses two `E // 2` `BalatroVecEnv` halves and a single-worker `ThreadPoolExecutor(max_workers=1)` so
    the two Rust pools never contend for CPU threads while overlapping completely with GPU inference.
    """

    def __init__(
        self,
        envs: tuple[BalatroVecEnv, BalatroVecEnv],
        net,
        dev: torch.device,
        curricula: tuple[TaskCurriculum, TaskCurriculum],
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
        lethal_generic_play_penalty: float = 0.0,
        skip_explore_prob: float = 0.0,
        mech_bonus_coef: float = 0.0,
        mech_bonus_ep_cap: float = 0.03,
    ) -> None:
        self.envs = envs
        self.curricula = curricula
        self.net = net
        self.dev = dev
        self.amp = bool(amp and dev.type == "cuda")
        self.log_dir = log_dir
        self.dynamic_reward_shaping = bool(dynamic_reward_shaping)
        self.reward_blind = float(reward_blind)
        self.reward_win = float(reward_win)
        self.reward_lose = float(reward_lose)
        self.toggle_cost = float(toggle_cost)
        self.unneeded_reorder_penalty = float(unneeded_reorder_penalty)
        self.lethal_generic_play_penalty = float(lethal_generic_play_penalty)
        self.skip_explore_prob = float(skip_explore_prob)
        self.mech_bonus_coef = float(mech_bonus_coef)
        self.mech_bonus_ep_cap = float(mech_bonus_ep_cap)
        self.n_half = envs[0].n
        assert envs[1].n == self.n_half
        self.slices = (slice(0, self.n_half), slice(self.n_half, 2 * self.n_half))
        self.seed_rngs = (
            np.random.default_rng(int(seed) + 999_983),
            np.random.default_rng(int(seed) + 1_999_983),
        )
        self._action_cat = _ACTION_CAT.copy()
        if bool(getattr(net.model, "joker_filters", False)):
            self._action_cat[_JOKER_FRONT_IDS] = 5
        self._gmap: dict[str, tuple[int, int, int]] = dict(getattr(net.model, "g", {}))

        # Bind pinned staging buffers directly to each env half
        self._pins: list[tuple[torch.Tensor, ...]] = []
        if dev.type == "cuda":
            for env in envs:
                op = torch.zeros(env._obs.shape, dtype=torch.float32, pin_memory=True)
                sp = torch.zeros(env._sel.shape, dtype=torch.float32, pin_memory=True)
                mp = torch.zeros(env._masks.shape, dtype=torch.uint8, pin_memory=True)
                spp = torch.zeros(env._specs.shape, dtype=torch.int32, pin_memory=True)
                hp = torch.zeros(env._hctx.shape, dtype=torch.int32, pin_memory=True)
                env._obs = op.numpy()
                env._sel = sp.numpy()
                env._masks = mp.numpy()
                env._specs = spp.numpy()
                env._hctx = hp.numpy()
                self._pins.append((op, sp, mp, spp, hp))

        self.prev_round = [np.zeros(self.n_half, dtype=np.int32) for _ in range(2)]
        self.cur_ante = [np.ones(self.n_half, dtype=np.int32) for _ in range(2)]
        self.ep_won_seen = [np.zeros(self.n_half, dtype=bool) for _ in range(2)]
        self.ep_blinds = [np.zeros(self.n_half, dtype=np.int32) for _ in range(2)]
        self.ep_ret = [np.zeros(self.n_half, dtype=np.float32) for _ in range(2)]
        self.ep_mech_bonus = [np.zeros(self.n_half, dtype=np.float32) for _ in range(2)]
        self.ep_mech_counts = [np.zeros((self.n_half, 5), dtype=np.int32) for _ in range(2)]
        self.completed_blinds: list[int] = []
        self.completed_returns: list[float] = []
        self.os: list[dict[str, np.ndarray]] = [{}, {}]
        self.infos: list[dict[str, Any]] = [{}, {}]
        self.inputs: list[tuple[Any, ...]] = [(), ()]
        self._last_x: torch.Tensor | None = None
        self._exec = ThreadPoolExecutor(max_workers=1, thread_name_prefix="balatro_env")

    def close(self) -> None:
        self._exec.shutdown(wait=True)
        for env in self.envs:
            try:
                env.close()
            except Exception:
                pass

    def _build_inputs(self, h: int, o: dict[str, np.ndarray], info: dict[str, Any]) -> tuple[Any, ...]:
        env = self.envs[h]
        if self._pins:
            op, sp, mp, spp, hp = self._pins[h]
            b = op.to(self.dev, non_blocking=True)
            sel = sp.to(self.dev, non_blocking=True)
            mask = mp.to(self.dev, non_blocking=True).bool()
            spec_t = spp.to(self.dev, non_blocking=True).long()
            hctx_t = hp.to(self.dev, non_blocking=True)
            hctx_np = env._hctx
        else:
            b = torch.from_numpy(env.obs_buffer).to(self.dev, non_blocking=True)
            sel = torch.from_numpy(o["selection"]).to(self.dev, non_blocking=True)
            mask = torch.from_numpy(info["action_mask"]).to(self.dev, non_blocking=True).bool()
            spec_t = torch.from_numpy(env._specs).to(self.dev, non_blocking=True).long()
            hctx_t = torch.from_numpy(env._hctx).to(self.dev, non_blocking=True)
            hctx_np = env._hctx
        return torch.cat([b, sel], dim=1), mask, spec_t, hctx_t, hctx_np

    def reset(self) -> None:
        for h in range(2):
            self.curricula[h].start()
            seeds = self.curricula[h].random_seeds(self.seed_rngs[h])
            o, info = self.envs[h].reset(seeds=seeds)
            self.cur_ante[h][:] = np.array([m.start_ante for m in self.curricula[h].cur], dtype=np.int32)
            self.curricula[h].after_reset()
            self.prev_round[h].fill(0)
            self.ep_won_seen[h].fill(False)
            self.ep_blinds[h].fill(0)
            self.ep_ret[h].fill(0.0)
            self.ep_mech_bonus[h].fill(0.0)
            self.ep_mech_counts[h].fill(0)
            self.os[h], self.infos[h] = o, info
            self.inputs[h] = self._build_inputs(h, o, info)
        self._last_x = torch.cat([self.inputs[0][0], self.inputs[1][0]], dim=0)

    @property
    def last_x(self) -> torch.Tensor:
        if self._last_x is None:
            self._last_x = torch.cat([self.inputs[0][0], self.inputs[1][0]], dim=0)
        return self._last_x

    def set_reward_blind(self, value: float) -> None:
        self.reward_blind = float(value)

    def set_mech_bonus(self, value: float) -> None:
        self.mech_bonus_coef = float(value)

    def set_start_frac(self, value: float) -> None:
        for cur in self.curricula:
            cur.set_start_frac(value)

    def rolling_stats(self) -> dict[str, Any]:
        from collections import deque
        from .config import STAKE_NAMES

        c0, c1 = self.curricula
        fresh = list(c0.fresh_recent) + list(c1.fresh_recent)
        pool = list(c0.pool_recent) + list(c1.pool_recent)
        nf = len(fresh)
        np_ = len(pool)
        fw = sum(w for w, _, _, _ in fresh)
        fa = sum(a for _, a, _, _ in fresh)
        gold = [(w, a) for w, a, _, st in fresh if st == 8]
        ng = len(gold)
        pw = sum(w for w, _, _ in pool)
        pa = sum(a for _, a, _ in pool)
        pgain = sum(max(0, a - sa) for _, a, sa in pool)
        tot_f = c0.total_fresh_games + c1.total_fresh_games
        tot_p = c0.total_pool_games + c1.total_pool_games
        deck_wr: dict[str, float] = {}
        for d in c0.deck_recent:
            vals = list(c0.deck_recent[d]) + list(c1.deck_recent[d])
            if vals:
                deck_wr[d] = sum(vals) / len(vals)
        stake_wr = {}
        stake_shares = {}
        for s in range(1, 9):
            sv = list(c0.stake_recent[s]) + list(c1.stake_recent[s])
            if sv:
                stake_wr[STAKE_NAMES[s - 1]] = sum(sv) / len(sv)
            stake_shares[STAKE_NAMES[s - 1]] = (c0.stake_games_total[s] + c1.stake_games_total[s]) / max(1, tot_f)
        tot_rec = nf + np_
        return {
            "win_fresh": (fw / nf) if nf > 0 else float("nan"),
            "win_fresh_gold": (sum(w for w, _ in gold) / ng) if ng > 0 else float("nan"),
            "ante_fresh": (fa / nf) if nf > 0 else float("nan"),
            "ante_fresh_gold": (sum(a for _, a in gold) / ng) if ng > 0 else float("nan"),
            "win_pool": (pw / np_) if np_ > 0 else float("nan"),
            "ante_pool": (pa / np_) if np_ > 0 else float("nan"),
            "ante_gain_pool": (pgain / np_) if np_ > 0 else float("nan"),
            "start_share": (np_ / tot_rec) if tot_rec > 0 else float(c0.start_frac),
            "fresh_games_total": tot_f,
            "pool_games_total": tot_p,
            "deck_win_rates": deck_wr,
            "stake_win_rates": stake_wr,
            "stake_shares": stake_shares,
        }

    def collect(self, buf: RolloutBuffer, T: int, update: int) -> dict[str, float]:
        model = self.net.model
        model.eval()
        prn = getattr(self.net, "pick_roll_nomask", None)

        illegal = dead_ends = softlocks = reorder_unneeded = 0
        lethal_generic_misses = skip_blinds = skip_opps = blinds_step = games = 0
        act_play = act_disc = act_shop = act_jmove = act_jfilter = total_actions = 0
        mech_bit_totals = np.zeros(5, dtype=np.int64)
        mech_bonus_sum = 0.0
        self.completed_blinds.clear()
        self.completed_returns.clear()

        gmap = self._gmap
        tc_off = gmap["tactical_ctx"][0] if "tactical_ctx" in gmap else -1
        pp_info = gmap.get("play_preview")
        sc_off = gmap["scalars"][0] if "scalars" in gmap else -1
        jk_info = gmap.get("jokers")
        hd_info = gmap.get("hand")

        futs: list[Any] = [None, None]
        pending_meta: list[tuple[int, np.ndarray, np.ndarray | None, np.ndarray | None] | None] = [None, None]

        def _finish_half(h: int) -> None:
            nonlocal illegal, dead_ends, softlocks, reorder_unneeded, blinds_step, games, mech_bonus_sum
            fut = futs[h]
            if fut is None:
                return
            o, r, term, trunc, info = fut.result()
            futs[h] = None
            pm_h = pending_meta[h]
            assert pm_h is not None
            t_prev, a_np_prev, has_bp_prev, lethal_prev = pm_h
            pending_meta[h] = None

            done = term | trunc
            illegal += int(info["illegal"].sum())
            dead_ends += int(info["dead_end"].sum())
            softlocks += int(info["softlocks_avoided"].sum())
            if "reorder_unneeded" in info:
                reorder_unneeded += int(info["reorder_unneeded"].sum())
            now_won = (info["won"].astype(bool) | (info["ante"] > 8)) & (~self.ep_won_seen[h])
            if self.dynamic_reward_shaping:
                now_lost = done & (~info["won"].astype(bool)) & (~self.ep_won_seen[h])
                r = (
                    r * np.float32(self.reward_blind)
                    + now_won.astype(np.float32) * np.float32(self.reward_win)
                    + now_lost.astype(np.float32) * np.float32(self.reward_lose)
                ).astype(np.float32)
            if self.toggle_cost > 0.0:
                is_ro = a_np_prev == _REORDER_JOKERS_ID
                if "reorder_unneeded" in info and has_bp_prev is not None:
                    ro_unneeded = info["reorder_unneeded"].astype(bool)
                    charge_ro = is_ro & (~(has_bp_prev & (~ro_unneeded)))
                else:
                    charge_ro = is_ro
                r = (r - np.float32(self.toggle_cost) * charge_ro.astype(np.float32)).astype(np.float32)
            if self.unneeded_reorder_penalty > 0.0 and "reorder_unneeded" in info:
                r = (r - np.float32(self.unneeded_reorder_penalty) * info["reorder_unneeded"].astype(np.float32)).astype(np.float32)
            if lethal_prev is not None:
                r = (r - np.float32(self.lethal_generic_play_penalty) * lethal_prev).astype(np.float32)
            r, mb_add = _apply_mech_bonus(
                r,
                info.get("mech_flags"),
                self.ep_mech_counts[h],
                self.ep_mech_bonus[h],
                self.mech_bonus_coef,
                self.mech_bonus_ep_cap,
                mech_bit_totals,
            )
            mech_bonus_sum += mb_add

            delta_b = np.maximum(0, info["round"] - self.prev_round[h])
            blinds_step += int(delta_b.sum())
            self.ep_blinds[h] += delta_b
            self.ep_ret[h] += r
            self.prev_round[h] = np.where(done, 0, info["round"])
            done_idx = np.flatnonzero(done)
            for i in done_idx:
                won = bool(info["won"][i])
                end_ante = int(info["ante"][i])
                self.curricula[h].game_over(i, won, end_ante)
                self.completed_blinds.append(int(self.ep_blinds[h][i]))
                self.completed_returns.append(float(self.ep_ret[h][i]))
                self.ep_blinds[h][i] = 0
                self.ep_ret[h][i] = 0.0
                self.ep_mech_bonus[h][i] = 0.0
                self.ep_mech_counts[h][i, :] = 0

            sl = self.slices[h]
            buf.stage_outcome_slice(t_prev, sl, r, done.astype(np.float32))
            if buf.track_aux:
                done_win = done | now_won
                ante_up = ((~done) & (info["ante"] > self.cur_ante[h])) | now_won
                done_ante = done | ante_up
                dlr_f = info["dollars"].astype(np.float32)
                dlr_sym = np.sign(dlr_f) * np.log1p(np.abs(dlr_f))
                buf.stage_aux_slice(t_prev, sl, now_won.astype(np.float32), done_win.astype(np.float32), ante_up.astype(np.float32), done_ante.astype(np.float32), dlr_sym)
            self.ep_won_seen[h] = np.where(done, False, self.ep_won_seen[h] | now_won)
            games += len(done_idx)
            next_antes = np.maximum(1, info["ante"].astype(np.int32))
            for i in done_idx:
                next_antes[i] = self.curricula[h].cur[i].start_ante
            self.cur_ante[h][:] = next_antes
            self.os[h], self.infos[h] = o, info
            self.inputs[h] = self._build_inputs(h, o, info)

        try:
            for t in range(T):
                for h in range(2):
                    _finish_half(h)
                    x, mask, spec_t, hctx_t, hctx_np = self.inputs[h]
                    a, lp, v, pk, sp, pm = model.act(
                        x, mask, spec_t, hctx_t, hctx_np, amp=self.amp, pick_fn=self.net.pick_roll, pick_roll_nomask=prn
                    )
                    pre_mask_np = self.infos[h]["action_mask"]
                    pre_obs_np = self.envs[h].obs_buffer
                    has_bp_bs = None
                    if self.toggle_cost > 0.0 and jk_info is not None:
                        jk_off, jk_r, jk_c = jk_info
                        j_blk = pre_obs_np[:, jk_off : jk_off + jk_r * jk_c].reshape(len(pre_obs_np), jk_r, jk_c)
                        j_cids = np.rint(j_blk[:, :, 1]).astype(np.int32)
                        j_alive = (j_blk[:, :, 0] > 0.5) & (j_blk[:, :, 6] < 0.5)
                        has_bp_bs = (j_alive & ((j_cids == _BP_CID) | (j_cids == _BS_CID))).any(axis=1)

                    bs_can_skip = pre_mask_np[:, _SKIP_BLIND_ID] & pre_mask_np[:, _SELECT_BLIND_ID]
                    if bs_can_skip.any():
                        skip_opps += int(bs_can_skip.sum())

                    apk = torch.cat([a[:, None], pk], dim=1).cpu().numpy()
                    a_np = np.ascontiguousarray(apk[:, 0], dtype=np.int32)
                    pk_np = np.ascontiguousarray(apk[:, 1:], dtype=np.int32)
                    if bs_can_skip.any():
                        skip_blinds += int((a_np == _SKIP_BLIND_ID).sum())

                    lethal_pen_mask = None
                    if self.lethal_generic_play_penalty > 0.0 and tc_off >= 0 and pp_info is not None:
                        suspect = (a_np == _PLAY_ID) & (pre_obs_np[:, tc_off] > 0.5)
                        if suspect.any():
                            pp_off, pp_r, pp_c = pp_info
                            lethal_pen_mask = np.zeros(len(a_np), dtype=np.float32)
                            for i in np.flatnonzero(suspect):
                                row = pre_obs_np[i]
                                # Exempt Hand-1 DNA / Sixth Sense (parity with RolloutCollector)
                                exempt = False
                                if sc_off >= 0 and jk_info is not None and float(row[sc_off + 34]) <= 0.5:
                                    jk_off, jk_r, jk_c = jk_info
                                    jmat = row[jk_off : jk_off + jk_r * jk_c].reshape(jk_r, jk_c)
                                    cids = {int(round(float(jr[1]))) for jr in jmat if jr[0] > 0.5 and jr[6] < 0.5}
                                    if _DNA_CID in cids:
                                        exempt = True
                                    elif _SIXTH_CID in cids and hd_info is not None:
                                        hd_off, hd_r, hd_c = hd_info
                                        hmat = row[hd_off : hd_off + hd_r * hd_c].reshape(hd_r, hd_c)
                                        for hr in hmat:
                                            if hr[0] > 0.5 and hr[6] < 0.5 and hr[7] < 0.5 and int(round(float(hr[1]))) != _STONE_CID and int(round(float(hr[2]))) == 6:
                                                exempt = True
                                                break
                                if exempt:
                                    continue
                                pp = row[pp_off : pp_off + pp_r * pp_c].reshape(pp_r, pp_c)
                                if any(pp[ht, 3] > 0.5 and bool(pre_mask_np[i, _PLAY_HAND_IDS[ht]]) for ht in range(12)):
                                    lethal_pen_mask[i] = 1.0
                                    lethal_generic_misses += 1

                    # Store GPU slice (stream-ordered; obs_pin[h] transfer completed during apk.cpu() sync above)
                    sl = self.slices[h]
                    buf.x[t, sl].copy_(x if buf.buf_dev == x.device else x.to(buf.buf_dev, non_blocking=True))
                    buf.m[t, sl] = mask
                    buf.a[t, sl] = a
                    buf.lp[t, sl] = lp
                    buf.behav_lp[t, sl] = lp
                    buf.v[t, sl] = v
                    buf.pk[t, sl] = pk
                    buf.sp[t, sl] = sp
                    buf.pm[t, sl] = pm
                    buf.actor_mask[t, sl].fill_(True)
                    buf.stage_step_meta_slice(t, sl, self.curricula[h].cur_is_pool_mask, self.cur_ante[h])

                    total_actions += len(a_np)
                    cats = np.bincount(self._action_cat[a_np], minlength=6)
                    act_play += int(cats[1])
                    act_disc += int(cats[2])
                    act_jmove += int(cats[3])
                    act_shop += int(cats[4])
                    act_jfilter += int(cats[5])

                    rseeds = self.curricula[h].random_seeds(self.seed_rngs[h])
                    pending_meta[h] = (t, a_np, has_bp_bs, lethal_pen_mask)
                    futs[h] = self._exec.submit(self.envs[h].step, a_np, pk_np, reset_seeds=rseeds)

            # Drain final step of both halves
            _finish_half(0)
            _finish_half(1)
        except Exception:
            for h in range(2):
                if futs[h] is not None:
                    try:
                        futs[h].result()
                    except Exception:
                        pass
            raise

        self._last_x = torch.cat([self.inputs[0][0], self.inputs[1][0]], dim=0)
        buf.flush_outcomes_to_gpu()
        if not bool((torch.isfinite(buf.x).all() & torch.isfinite(self._last_x).all()).item()):
            for t in range(T):
                if not bool(torch.isfinite(buf.x[t]).all().item()):
                    bad = ~np.isfinite(buf.x[t].detach().cpu().numpy())
                    rows = np.flatnonzero(bad.any(1))
                    raise RuntimeError(f"Non-finite obs features at update {update}: env={int(rows[0]) if rows.size else -1}")
            raise RuntimeError(f"Non-finite final obs features at update {update}")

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
            "act_jfilter_share": act_jfilter / denom,
            "reorder_unneeded_share": reorder_unneeded / denom,
            "lethal_generic_misses": float(lethal_generic_misses),
            "skip_rate": float(skip_blinds / skip_opps) if skip_opps > 0 else 0.0,
            "solver_override_share": 0.0,
            "actor_active_share": 1.0,
            "mech_bonus_mean": float(mech_bonus_sum / denom),
            "mech_dna": float(mech_bit_totals[0]),
            "mech_rc": float(mech_bit_totals[1]),
            "mech_dag": float(mech_bit_totals[2]),
            "mech_trd": float(mech_bit_totals[3]),
            "mech_six": float(mech_bit_totals[4]),
        }
