"""Batched GPU critic counterfactual weights (`CombatEconWeights`) for Phase E2 solver coupling.

Computes run-calibrated post-blind marginal weights
`[v0_clear, w_dollar, w_blue_seal, w_purple_seal, w_scale_tick, safety_delta_p]`
via in-distribution counterfactual observation perturbations and caches them per
`(slot, blind)` so combat steps reuse exact blind-calibrated weights with tiny GPU cost.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch

from ..sim.env import IDS

COMBAT_WEIGHT_COLS: int = 6

_STATE_SELECTING_HAND: int = 1
_EMPRESS_CID: float = float(IDS["center"]["c_empress"] + 1)
_VAGABOND_CID: int = int(IDS["center"]["j_vagabond"] + 1)

# Exact Planet (d_chips, d_mult) per level in `HandType::ALL` order (sim/src/data/primitives.rs).
_HAND_LEVEL_DELTAS: tuple[tuple[float, float], ...] = (
    (50.0, 3.0),   # Flush Five
    (40.0, 4.0),   # Flush House
    (35.0, 3.0),   # Five of a Kind
    (40.0, 4.0),   # Straight Flush
    (30.0, 3.0),   # Four of a Kind
    (25.0, 2.0),   # Full House
    (15.0, 2.0),   # Flush
    (30.0, 3.0),   # Straight
    (20.0, 2.0),   # Three of a Kind
    (20.0, 1.0),   # Two Pair
    (15.0, 1.0),   # Pair
    (10.0, 1.0),   # High Card
)

_SCALER_SPECS: tuple[tuple[int, str, float], ...] = tuple(
    [
        (int(IDS["center"][k]) + 1, mode, step)
        for k, (mode, step) in {
            "j_green_joker": ("mult", 1.0),
            "j_ride_the_bus": ("mult", 1.0),
            "j_trousers": ("mult", 2.0),
            "j_red_card": ("mult", 3.0),
            "j_flash": ("mult", 2.0),
            "j_ceremonial": ("mult", 2.0),
            "j_square": ("chips", 4.0),
            "j_wee": ("chips", 8.0),
            "j_runner": ("chips", 15.0),
            "j_castle": ("chips", 3.0),
            "j_constellation": ("xmult", 0.1),
            "j_vampire": ("xmult", 0.1),
            "j_hologram": ("xmult", 0.25),
            "j_lucky_cat": ("xmult", 0.25),
            "j_campfire": ("xmult", 0.25),
            "j_obelisk": ("xmult", 0.2),
            "j_steel_joker": ("xmult", 0.2),
            "j_madness": ("xmult", 0.5),
            "j_yorick": ("xmult", 1.0),
            "j_caino": ("xmult", 1.0),
        }.items()
        if k in IDS.get("center", {})
    ]
)
_SCALER_CID_LUT: dict[int, tuple[str, float]] = {cid: (mode, step) for cid, mode, step in _SCALER_SPECS}


@torch.no_grad()
def predict_pwin_tensor(
    model,
    obs_t: torch.Tensor,
    *,
    amp: bool = False,
    value_source: str = "auto",
    critic_is_pwin: bool = False,
    seed_folds: torch.Tensor | None = None,
    critic_fold_models: Sequence[Any] | None = None,
    lcb_beta: float = 0.0,
    detached_critic: Any | None = None,
) -> torch.Tensor:
    """Evaluates `[0, 1]` `P(win)` cleanly across scalar, HL-Gauss, and P(win)-critic / OOF / LCB models."""
    use_amp = bool(amp and obs_t.device.type == "cuda")
    beta = float(lcb_beta)
    eff_dc = detached_critic if detached_critic is not None else getattr(model, "_detached_critic", None)
    if eff_dc is not None:
        dc_blend = float(getattr(model, "_detached_critic_blend", 1.0))
        has_folds = getattr(model, "critic_folds", None) is not None
        with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
            out = model(obs_t, extra=True, return_folds=(dc_blend < 1.0 and has_folds))
            ro = out[3][:, 0].float()
            dc_v = eff_dc.predict_lcb(ro, obs_t, seed_folds=seed_folds, lcb_beta=beta)
            if dc_blend < 1.0:
                if has_folds and len(out) > 6 and out[6] is not None:
                    vf = model.critic_folds.values_from_logits(out[6])
                    base_v = model.critic_folds.aggregate_lcb(vf, seed_folds, lcb_beta=beta)
                else:
                    base_v = out[1].float()
                return (dc_blend * dc_v + (1.0 - dc_blend) * base_v.clamp(0.0, 1.0)).clamp(0.0, 1.0)
        return dc_v.clamp(0.0, 1.0)
    if critic_fold_models:
        if len(critic_fold_models) == 1:
            fm0 = critic_fold_models[0]
            return predict_pwin_tensor(
                fm0,
                obs_t,
                amp=use_amp,
                value_source=value_source,
                critic_is_pwin=bool(critic_is_pwin or getattr(fm0, "critic_type", "") == "hl_gauss_pwin"),
                seed_folds=seed_folds,
                critic_fold_models=None,
                lcb_beta=beta,
            )
        vals = torch.stack(
            [
                predict_pwin_tensor(
                    fm,
                    obs_t,
                    amp=use_amp,
                    value_source=value_source,
                    critic_is_pwin=bool(critic_is_pwin or getattr(fm, "critic_type", "") == "hl_gauss_pwin"),
                    seed_folds=None,
                    critic_fold_models=None,
                    lcb_beta=0.0,
                )
                for fm in critic_fold_models
            ],
            dim=1,
        ).float()
        m_cnt = len(critic_fold_models)
        if seed_folds is not None and m_cnt >= 3:
            m_idx = torch.arange(m_cnt, device=vals.device, dtype=seed_folds.dtype)
            oof = (seed_folds[:, None] % m_cnt) != m_idx[None, :]
            oof = torch.where(seed_folds[:, None] < 0, torch.ones_like(oof), oof)
            oof_f = oof.float()
            cnt = oof_f.sum(dim=1, keepdim=True).clamp(min=1.0)
            mu = (vals * oof_f).sum(dim=1, keepdim=True) / cnt
            var = (((vals - mu) ** 2) * oof_f).sum(dim=1, keepdim=True) / cnt
            mu_s = mu.squeeze(1)
            std = var.clamp(min=0.0).sqrt().squeeze(1)
            return (mu_s - beta * std).clamp(0.0, 1.0) if beta != 0.0 else mu_s.clamp(0.0, 1.0)
        if seed_folds is not None and m_cnt == 2:
            m_idx = torch.arange(m_cnt, device=vals.device, dtype=seed_folds.dtype)
            oof = (seed_folds[:, None] % m_cnt) != m_idx[None, :]
            oof = torch.where(seed_folds[:, None] < 0, torch.ones_like(oof), oof)
            oof_f = oof.float()
            return ((vals * oof_f).sum(dim=1) / oof_f.sum(dim=1).clamp(min=1.0)).clamp(0.0, 1.0)
        mu_s = vals.mean(dim=1)
        if beta != 0.0 and m_cnt >= 2:
            std = vals.std(dim=1, unbiased=False)
            return (mu_s - beta * std).clamp(0.0, 1.0)
        return mu_s.clamp(0.0, 1.0)

    is_pwin_head = bool(critic_is_pwin or getattr(model, "critic_type", "") == "hl_gauss_pwin")
    if value_source == "value" or (is_pwin_head and value_source == "auto"):
        if getattr(model, "critic_folds", None) is not None:
            return model.predict_value_lcb(obs_t, seed_folds=seed_folds, lcb_beta=beta, amp=use_amp).clamp(0.0, 1.0)
        with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
            _, val_t = model(obs_t, extra=False)
        return val_t.float().clamp(0.0, 1.0)
    v_pred, aux_preds = model.predict_value_and_aux(obs_t, amp=use_amp)
    if aux_preds is not None and (
        value_source == "aux"
        or float(model.aux.net[2].weight.abs().sum().item()) > 1e-6
    ):
        return aux_preds[0].float().clamp(0.0, 1.0)
    return torch.sigmoid((v_pred.float() - 10.0) / 5.0)


def prior_combat_weights_np(
    obs_np: np.ndarray,
    gmap: dict[str, tuple[int, int, int]],
) -> np.ndarray:
    """Computes Rust-equivalent heuristic `CombatEconWeights` rows `(M, 6)` from flat observations."""
    m = obs_np.shape[0]
    out = np.zeros((m, COMBAT_WEIGHT_COLS), dtype=np.float64)
    sc_off = gmap["scalars"][0]
    ct_off = gmap["counts"][0]
    jk_off, jk_r, jk_c = gmap["jokers"]

    antes = np.clip(np.rint(obs_np[:, sc_off + 10]), 1.0, 16.0)
    dollars = obs_np[:, sc_off + 12].astype(np.float64)
    caps = np.maximum(25.0, obs_np[:, sc_off + 24].astype(np.float64))
    cons_lim = np.maximum(1.0, np.floor(obs_np[:, sc_off + 22].astype(np.float64)))
    cons_cnt = np.rint(obs_np[:, ct_off + 2]).astype(np.float64)
    cons_room = cons_cnt < cons_lim

    jmat = obs_np[:, jk_off : jk_off + jk_r * jk_c].reshape(m, jk_r, jk_c)
    alive_j = (jmat[:, :, 0] > 0.5) & (jmat[:, :, 6] < 0.5)
    has_vagabond = ((np.rint(jmat[:, :, 1]).astype(np.int32) == _VAGABOND_CID) & alive_j).any(axis=1)

    v0 = np.where(antes <= 2.0, 0.55, np.where(antes <= 5.0, 0.65, 0.78))
    below_cap = dollars < caps
    w_dlr = np.where(
        has_vagabond & cons_room & (dollars <= 4.0),
        0.002,
        np.where(below_cap, 0.014, 0.006),
    )
    w_blue = np.where(cons_room, 0.028, 0.008)
    w_purp = np.where(cons_room, 0.030, 0.0)
    w_scl = np.where(antes <= 4.0, 0.008, 0.004)

    out[:, 0] = v0
    out[:, 1] = w_dlr
    out[:, 2] = w_blue
    out[:, 3] = w_purp
    out[:, 4] = w_scl
    out[:, 5] = 0.008
    return out


@torch.no_grad()
def compute_combat_weights_batch(
    model,
    x_t: torch.Tensor,
    gmap: dict[str, tuple[int, int, int]],
    *,
    critic_is_pwin: bool = True,
    value_source: str = "auto",
    amp: bool = True,
    prior_blend: float = 0.20,
    obs_np: np.ndarray | None = None,
) -> np.ndarray:
    """Computes batched critic finite-difference `CombatEconWeights` `(M, 6)` for `x_t`.

    Evaluates 5 counterfactual copies `[base, +$10, +2 Planet, +1 Tarot, +3 Scale]`
    in a single forward pass (`5*M`) and blends cleanly with heuristic priors so
    Vagabond and full-consumable slot rules remain respected.
    """
    m = int(x_t.shape[0])
    if m == 0:
        return np.zeros((0, COMBAT_WEIGHT_COLS), dtype=np.float64)

    if obs_np is None:
        obs_np = x_t.detach().cpu().numpy()
    prior_np = prior_combat_weights_np(obs_np, gmap)

    has_pwin_source = bool(
        critic_is_pwin
        or getattr(model, "critic_type", "") == "hl_gauss_pwin"
        or (
            getattr(model, "aux", None) is not None
            and float(model.aux.net[2].weight.abs().sum().item()) > 1e-6
        )
    )
    if not has_pwin_source:
        return prior_np

    dev = x_t.device
    sc_off = gmap["scalars"][0]
    hl_off, hl_r, hl_c = gmap["hand_levels"]
    ct_off = gmap["counts"][0]
    jk_off, jk_r, jk_c = gmap["jokers"]
    cs_off, cs_r, cs_c = gmap["consumables"]

    x_cf = x_t.repeat(5, 1).clone()
    rows = torch.arange(m, device=dev, dtype=torch.long)

    # 1) +$10 dollar counterfactual -> index [M : 2M]
    x_cf[m : 2 * m, sc_off + 12] += 10.0

    # 2) +2 Planet levels on most_played_hand -> index [2M : 3M]
    deltas_t = torch.tensor(_HAND_LEVEL_DELTAS, device=dev, dtype=x_cf.dtype)
    most_ht = torch.clamp(torch.round(x_t[:, sc_off + 42]).long(), 0, hl_r - 1)
    hl_view = x_cf[2 * m : 3 * m, hl_off : hl_off + hl_r * hl_c].view(m, hl_r, hl_c)
    hl_view[rows, most_ht, 0] += 2.0
    hl_view[rows, most_ht, 1] += 2.0 * deltas_t[most_ht, 0]
    hl_view[rows, most_ht, 2] += 2.0 * deltas_t[most_ht, 1]
    hl_view[rows, most_ht, 4] = 1.0

    # 3) +1 Tarot in first free consumable slot -> index [3M : 4M]
    cons_lim = torch.clamp(torch.floor(x_t[:, sc_off + 22]), min=1.0)
    cons_cnt = torch.round(x_t[:, ct_off + 2])
    cons_room = cons_cnt < cons_lim
    cs_view = x_cf[3 * m : 4 * m, cs_off : cs_off + cs_r * cs_c].view(m, cs_r, cs_c)
    empty_mask = cs_view[:, :, 0] < 0.5
    has_empty = empty_mask.any(dim=1) & cons_room
    if bool(has_empty.any().item()):
        e_slots = empty_mask.int().argmax(dim=1)
        upd_rows = rows[has_empty]
        upd_slots = e_slots[has_empty]
        cs_view[upd_rows, upd_slots, 0] = 1.0
        cs_view[upd_rows, upd_slots, 1] = _EMPRESS_CID
        cs_view[upd_rows, upd_slots, 9] = 3.0
        cs_view[upd_rows, upd_slots, 10] = 1.0
        x_cf[3 * m + upd_rows, ct_off + 2] += 1.0

    # 4) +3 scaling ticks counterfactual -> index [4M : 5M]
    jk_view = x_cf[4 * m : 5 * m, jk_off : jk_off + jk_r * jk_c].view(m, jk_r, jk_c)
    hl_scl_view = x_cf[4 * m : 5 * m, hl_off : hl_off + hl_r * hl_c].view(m, hl_r, hl_c)
    jk_obs = obs_np[:, jk_off : jk_off + jk_r * jk_c].reshape(m, jk_r, jk_c)
    for i in range(m):
        scaled = False
        for slot_i in range(jk_r):
            if jk_obs[i, slot_i, 0] <= 0.5 or jk_obs[i, slot_i, 6] > 0.5 or jk_obs[i, slot_i, 7] > 0.5:
                continue
            cid = int(round(float(jk_obs[i, slot_i, 1])))
            spec = _SCALER_CID_LUT.get(cid)
            if spec is None:
                continue
            mode, step = spec
            delta = 3.0 * step
            if mode == "mult":
                jk_view[i, slot_i, 14] += delta
                jk_view[i, slot_i, 22] += delta
            elif mode == "chips":
                jk_view[i, slot_i, 18] += delta
                jk_view[i, slot_i, 22] += delta
            else:
                jk_view[i, slot_i, 15] += delta
                jk_view[i, slot_i, 22] += delta
            scaled = True
            break
        if not scaled:
            ht_i = int(most_ht[i].item())
            hl_scl_view[i, ht_i, 2] += 3.0

    preds = predict_pwin_tensor(
        model,
        x_cf,
        amp=amp,
        value_source=value_source,
        critic_is_pwin=critic_is_pwin,
    ).view(5, m)
    v0 = preds[0].clamp(0.01, 0.999)
    dw_dlr = ((preds[1] - preds[0]) / 10.0).clamp(0.0, 0.06)
    dw_blue = ((preds[2] - preds[0]) / 2.0).clamp(0.0, 0.12) * torch.where(cons_room, 1.0, 0.28)
    dw_purp = (preds[3] - preds[0]).clamp(0.0, 0.14) * cons_room.float()
    dw_scl = ((preds[4] - preds[0]) / 3.0).clamp(0.0, 0.06)
    safety = (0.005 + 0.006 * v0).clamp(0.004, 0.012)

    critic_np = torch.stack([v0, dw_dlr, dw_blue, dw_purp, dw_scl, safety], dim=1).cpu().numpy().astype(np.float64)

    # Guard Vagabond (dollars <= 4): keep modest dollar greed matching heuristic prior
    dollars = obs_np[:, sc_off + 12].astype(np.float64)
    alive_j = (jk_obs[:, :, 0] > 0.5) & (jk_obs[:, :, 6] < 0.5)
    has_vag = ((np.rint(jk_obs[:, :, 1]).astype(np.int32) == _VAGABOND_CID) & alive_j).any(axis=1)
    cons_r_np = cons_room.cpu().numpy()
    vag_low = has_vag & cons_r_np & (dollars <= 4.0)
    if vag_low.any():
        critic_np[vag_low, 1] = prior_np[vag_low, 1]

    alpha = float(np.clip(prior_blend, 0.0, 1.0))
    blended = (1.0 - alpha) * critic_np + alpha * prior_np
    blended[~cons_r_np, 3] = 0.0
    blended[:, 0] = np.clip(blended[:, 0], 0.01, 0.999)
    blended[:, 1] = np.clip(blended[:, 1], 0.0005, 0.06)
    blended[:, 2] = np.clip(blended[:, 2], 0.001, 0.12)
    blended[:, 3] = np.clip(blended[:, 3], 0.0, 0.14)
    blended[:, 4] = np.clip(blended[:, 4], 0.0005, 0.06)
    blended[:, 5] = np.clip(blended[:, 5], 0.004, 0.012)
    return np.ascontiguousarray(blended, dtype=np.float64)


class CombatWeightsEstimator:
    """Blind-cached per-slot wrapper returning `(n_slots, 6)` neural `CombatEconWeights`."""

    def __init__(
        self,
        model,
        device: torch.device,
        max_slots: int,
        *,
        critic_is_pwin: bool = True,
        value_source: str = "auto",
        amp: bool = True,
        prior_blend: float = 0.20,
    ) -> None:
        self.model = model
        self.device = device
        self.max_slots = max(1, int(max_slots))
        self.gmap: dict[str, tuple[int, int, int]] = dict(getattr(model, "g", {}))
        self.critic_is_pwin = bool(critic_is_pwin or getattr(model, "critic_type", "") == "hl_gauss_pwin")
        self.value_source = str(value_source)
        self.amp = bool(amp and device.type == "cuda")
        self.prior_blend = float(prior_blend)

        self._cache = np.zeros((self.max_slots, COMBAT_WEIGHT_COLS), dtype=np.float64)
        self._keys = np.full((self.max_slots, 4), -1, dtype=np.int64)
        self._valid = np.zeros(self.max_slots, dtype=bool)
        self.recompute_calls = 0
        self.states_computed = 0

    def invalidate(self, slot_mask: np.ndarray | None = None) -> None:
        """Clears cached weights globally or on finished/reloaded slots."""
        if slot_mask is None:
            self._valid.fill(False)
            self._keys.fill(-1)
            return
        m = np.asarray(slot_mask, dtype=bool)[: self.max_slots]
        self._valid[: len(m)][m] = False
        self._keys[: len(m)][m] = -1

    def get_weights(
        self,
        obs_np: np.ndarray,
        sel_np: np.ndarray,
        x_t: torch.Tensor | None = None,
        *,
        slot_indices: np.ndarray | None = None,
        active_mask: np.ndarray | None = None,
        force_refresh: bool = False,
    ) -> np.ndarray:
        """Returns contiguous `(len(obs_np), 6)` float64 weights, refreshing on blind boundaries."""
        n = int(obs_np.shape[0])
        if n == 0:
            return np.zeros((0, COMBAT_WEIGHT_COLS), dtype=np.float64)

        sc_off = self.gmap["scalars"][0]
        ct_off = self.gmap["counts"][0]
        slots = np.arange(n, dtype=np.int64) if slot_indices is None else np.asarray(slot_indices, dtype=np.int64)
        in_combat = obs_np[:, sc_off + _STATE_SELECTING_HAND] > 0.5
        if active_mask is not None:
            in_combat = in_combat & np.asarray(active_mask, dtype=bool)

        out = prior_combat_weights_np(obs_np, self.gmap)
        combat_pos = np.flatnonzero(in_combat)
        if combat_pos.size == 0:
            return out

        keys_now = np.stack(
            [
                np.rint(obs_np[combat_pos, sc_off + 10]).astype(np.int64),
                np.rint(obs_np[combat_pos, sc_off + 11]).astype(np.int64),
                np.rint(obs_np[combat_pos, sc_off + 16]).astype(np.int64),
                np.rint(obs_np[combat_pos, ct_off + 1]).astype(np.int64),
            ],
            axis=1,
        )
        c_slots = slots[combat_pos]
        can_cache = bool(slot_indices is not None or n <= self.max_slots) and (not force_refresh)
        if can_cache:
            key_match = self._valid[c_slots] & np.all(self._keys[c_slots] == keys_now, axis=1)
            need_mask = ~key_match
        else:
            need_mask = np.ones(len(combat_pos), dtype=bool)

        if can_cache and not need_mask.any():
            out[combat_pos] = self._cache[c_slots]
            return out

        miss_pos = combat_pos[need_mask]
        if x_t is None:
            x_sub = torch.cat(
                [
                    torch.from_numpy(obs_np[miss_pos]).to(self.device),
                    torch.from_numpy(sel_np[miss_pos]).to(self.device),
                ],
                dim=1,
            )
        else:
            x_sub = x_t.index_select(0, torch.from_numpy(miss_pos).to(self.device, dtype=torch.long))

        fresh_w = compute_combat_weights_batch(
            self.model,
            x_sub,
            self.gmap,
            critic_is_pwin=self.critic_is_pwin,
            value_source=self.value_source,
            amp=self.amp,
            prior_blend=self.prior_blend,
            obs_np=obs_np[miss_pos],
        )
        self.recompute_calls += 1
        self.states_computed += int(len(miss_pos))

        out[miss_pos] = fresh_w
        if can_cache:
            miss_slots = slots[miss_pos]
            self._cache[miss_slots] = fresh_w
            self._keys[miss_slots] = keys_now[need_mask]
            self._valid[miss_slots] = True
            hit_pos = combat_pos[~need_mask]
            if hit_pos.size > 0:
                out[hit_pos] = self._cache[slots[hit_pos]]
        return out
