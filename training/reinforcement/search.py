"""Risk-gated determinized lookahead search (`Run95RoundSearch`) for `Policy` on `BalatroEnv`.

Adapted from `namecallfilter/antezero` (`round_search.py`) to our 152-action `run95` policy:
- Within a round (`SelectingHand`), evaluates the greedy action across `gate` determinized
  worlds (`resample_hidden`). If every world clears the blind, plays greedy immediately.
- Otherwise evaluates top-K legal actions + sampled policy actions on those `gate` worlds,
  takes up to `keep` finalists onto `final` fresh worlds, and picks the best clearer
  (ties broken by chip fraction toward the blind, then greedy).
- With `endgame=True`, also searches Ante-8 shops, packs, and boss rerolls to end-of-game,
  overriding greedy only when statistically significant (`p < 0.05` exact sign test).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from typing import Any, Sequence

import numpy as np
import torch

from ..models import hand_select as HS
from ..sim.env import ACTION_INDEX, ACTIONS, BalatroEnv, BalatroVecEnv, DECKS

_REORDER_ID = ACTION_INDEX["REORDER_JOKERS"]
_REROLL_BOSS_ID = ACTION_INDEX["REROLL_BOSS"]
_ROLL_MAX = 80
_GAME_MAX = 800
_EG_ALPHA = 0.05


def _world_seed(game_id: int, decision_id: int, world_idx: int, stage: int) -> int:
    """Deterministic resample seed derived solely from `(game_id, decision_id, world_idx, stage)`."""
    x = (
        (int(game_id) * 0x9E37_79B1)
        ^ (int(decision_id) * 0x85EB_CA77)
        ^ (int(world_idx) * 0xC2B2_AE3D)
        ^ (int(stage) * 0x27D4_EB2F)
    )
    return int(x & 0x7FFF_FFFF_FFFF_FFFF)


def _sign_test_p(a_wins: list[float], b_wins: list[float]) -> float:
    """One-sided exact sign test probability that `a` beats `b` by chance on discordant worlds."""
    wins_a = sum(1 for x, y in zip(a_wins, b_wins) if x > y)
    n_disc = sum(1 for x, y in zip(a_wins, b_wins) if x != y)
    if n_disc == 0:
        return 1.0
    return sum(math.comb(n_disc, k) for k in range(wins_a, n_disc + 1)) / float(2**n_disc)


@dataclass(frozen=True, slots=True)
class SearchDecision:
    action: int
    picks: list[int]
    confidence: float
    value: float
    top3_str: str
    used_search: bool = False
    overrode_greedy: bool = False
    greedy_clears: int = 0
    chosen_clears: int = 0
    worlds: int = 0
    note: str = ""


class Run95RoundSearch:
    """Risk-gated determinized round & optional endgame search for `run95` checkpoints."""

    def __init__(
        self,
        net,
        device: torch.device,
        *,
        gate: int = 16,
        final: int = 32,
        keep: int = 4,
        top_k: int = 5,
        samples: int = 12,
        min_ante: int = 1,
        endgame: bool = False,
        eg_gate: int = 8,
        eg_final: int = 32,
        eg_keep: int = 2,
        eg_min_ante: int = 8,
        threads: int = 16,
        amp: bool = True,
        reorder_mask: bool = True,
    ) -> None:
        self.net = net
        self.model = net.model
        self.device = device
        self.gate = max(1, int(gate))
        self.final = max(2, int(final))
        self.keep = max(1, int(keep))
        self.top_k = max(1, int(top_k))
        self.samples = max(0, int(samples))
        self.min_ante = int(min_ante)
        self.endgame = bool(endgame)
        self.eg_gate = max(1, int(eg_gate))
        self.eg_final = max(2, int(eg_final))
        self.eg_keep = max(1, int(eg_keep))
        self.eg_min_ante = int(eg_min_ante)
        self.threads = int(threads)
        self.amp = bool(amp and device.type == "cuda")
        self.reorder_mask = bool(reorder_mask)
        self._vec: BalatroVecEnv | None = None

        # Runtime accounting
        self.searches_round = 0
        self.gate_passes = 0
        self.overrides_round = 0
        self.searches_endgame = 0
        self.overrides_endgame = 0

    def _get_vec(self, min_slots: int) -> BalatroVecEnv:
        cap = max(64, int(min_slots))
        if self._vec is None or self._vec.n < cap:
            if self._vec is not None:
                self._vec.close()
            self._vec = BalatroVecEnv(
                cap,
                threads=min(self.threads, cap),
                max_steps=3000,
                endless_ante=8,
                reorder_mask=self.reorder_mask,
                obs_hide_face_down=True,
                disable_softlocks=True,
            )
        return self._vec

    def close(self) -> None:
        if self._vec is not None:
            self._vec.close()
            self._vec = None

    @torch.no_grad()
    def _greedy_and_candidates(
        self,
        env: BalatroEnv,
        info: dict[str, Any],
        *,
        include_all_legal: bool = False,
    ) -> tuple[tuple[int, list[int]], float, float, str, list[tuple[int, tuple[int, ...]]]]:
        mask_np = info["action_mask"]
        legal_idxs = np.flatnonzero(mask_np)
        if len(legal_idxs) == 0:
            raise RuntimeError("No legal actions in state")

        x = torch.from_numpy(env.full_obs[None]).to(self.device)
        mask_t = torch.from_numpy(mask_np[None]).to(self.device)
        spec_t = torch.from_numpy(info["sel_spec"][None]).to(self.device).long()
        hctx_np = info["hand_ctx"][None]
        hctx_t = torch.from_numpy(hctx_np).to(self.device)

        with torch.autocast("cuda", torch.bfloat16, enabled=self.amp):
            out = self.model(x, extra=True)
            logits, val_t, hand_x, glob_h, hand_info, joker_h = out
            lp_a, _ = self.model.action_dist(logits, glob_h, mask_t)

        probs = lp_a[0].exp()
        greedy_a = int(lp_a.argmax(-1).item())
        conf = float(probs[greedy_a].item())
        val = float(val_t[0].float().item())

        k = min(3, len(legal_idxs))
        top_p, top_i = probs.topk(k)
        top3_str = "  ".join(
            f"{rk}. {ACTIONS[int(ai.item())]} {float(pi.item()):.0%}"
            for rk, (pi, ai) in enumerate(zip(top_p, top_i), 1)
            if float(pi.item()) >= 0.005
        )

        # Actions to decode with greedy card picks
        if include_all_legal:
            cand_acts = [int(i) for i in legal_idxs if int(i) != _REORDER_ID]
        else:
            top_n = min(self.top_k + 1, len(legal_idxs))
            cand_acts = [int(i) for i in probs.topk(top_n).indices.tolist() if int(i) != _REORDER_ID][: self.top_k]
        if greedy_a not in cand_acts and greedy_a != _REORDER_ID:
            cand_acts.insert(0, greedy_a)
        elif greedy_a in cand_acts and cand_acts[0] != greedy_a:
            cand_acts.remove(greedy_a)
            cand_acts.insert(0, greedy_a)

        cands: list[tuple[int, tuple[int, ...]]] = []
        seen: set[tuple[int, tuple[int, ...]]] = set()

        def add_cand(aid: int, pks: Sequence[int]) -> None:
            key = (int(aid), tuple(int(p) for p in pks if int(p) >= 0))
            if key not in seen:
                seen.add(key)
                cands.append(key)

        # Decode greedy card picks batched across cand_acts
        if cand_acts:
            nb = len(cand_acts)
            a_b = torch.tensor(cand_acts, device=self.device, dtype=torch.long)
            vi_b = self.model.sel_vmap[a_b]
            sp_b = spec_t.expand(nb, -1, -1).gather(1, vi_b.clamp(min=0)[:, None, None].expand(-1, 1, 3)).squeeze(1)
            lo_b, hi_b, el_b = sp_b.unbind(1)
            hi_b = torch.where(vi_b >= 0, hi_b, torch.full_like(hi_b, -1))
            tgt_b = torch.where((vi_b >= 0) & (hi_b >= 0), self.model.sel_ht[vi_b.clamp(min=0)], -1)
            msk_b = HS.HandMasker(hctx_t.expand(nb, -1), tgt_b, boss=True, ctx_host=np.repeat(hctx_np, nb, axis=0))
            with torch.autocast("cuda", torch.bfloat16, enabled=self.amp):
                pk_b, _, _ = self.model.pick_cards(
                    hand_x.float().expand(nb, *hand_x.shape[1:]),
                    glob_h.float().expand(nb, *glob_h.shape[1:]),
                    vi_b,
                    lo_b,
                    hi_b,
                    el_b,
                    hand_info=tuple(t.expand(nb, *t.shape[1:]) for t in hand_info),
                    masker=msk_b,
                    record=False,
                    joker_h=joker_h.float().expand(nb, *joker_h.shape[1:]),
                    greedy=True,
                )
            for aid, row in zip(cand_acts, pk_b.tolist()):
                add_cand(aid, row)

        greedy_pair = cands[0] if cands else (greedy_a, ())

        # Add stochastic policy samples (both action verb and card sequence)
        if not include_all_legal and self.samples > 0:
            ns = self.samples
            x_s = x.expand(ns, -1)
            mask_s = mask_t.expand(ns, -1)
            # Disallow free joker reorders in candidate samples
            if _REORDER_ID < mask_s.shape[1]:
                mask_s = mask_s.clone()
                mask_s[:, _REORDER_ID] = False
            if mask_s.any():
                a_s, _, _, pk_s, _, _ = self.model.act(
                    x_s,
                    mask_s,
                    spec_t.expand(ns, -1, -1),
                    hctx_t.expand(ns, -1),
                    np.repeat(hctx_np, ns, axis=0),
                    amp=self.amp,
                    pick_fn=self.net.pick_roll,
                    greedy=False,
                )
                for aid, row in zip(a_s.tolist(), pk_s.tolist()):
                    if aid != _REORDER_ID:
                        add_cand(aid, row)

        return (greedy_pair[0], list(greedy_pair[1])), conf, val, top3_str, cands

    @torch.no_grad()
    def _rollout_candidates(
        self,
        env: BalatroEnv,
        cands: list[tuple[int, tuple[int, ...]]],
        world_seeds: list[int],
        *,
        mode: str,
    ) -> list[list[tuple[bool, float]]]:
        """Evaluates `len(cands)` initial actions across `len(world_seeds)` determinized worlds.

        Returns `[cand_idx][world_idx] -> (cleared_or_won, score_fraction)`.
        """
        m = len(cands)
        w_n = len(world_seeds)
        n_total = m * w_n
        vec = self._get_vec(n_total)

        snap_list = [env for _ in range(n_total)]
        seed_list: list[int | None] = []
        init_a = np.zeros(vec.n, dtype=np.int32)
        init_pk = np.full((vec.n, 5), -1, dtype=np.int32)

        idx = 0
        for aid, pks in cands:
            for ws in world_seeds:
                seed_list.append(ws)
                init_a[idx] = aid
                for pj, pval in enumerate(pks[:5]):
                    init_pk[idx, pj] = pval
                idx += 1
        while len(snap_list) < vec.n:
            snap_list.append(env)
            seed_list.append(None)

        o, info = vec.load_from_envs(snap_list, seed_list)
        statuses0 = vec.game_statuses()
        last_frac = np.array(
            [min(1.0, st[3] / st[4]) if st[4] > 0 else 1.0 for st in statuses0[:n_total]],
            dtype=np.float32,
        )
        stopped = np.zeros(vec.n, dtype=bool)
        stopped[n_total:] = True
        won_flag = np.zeros(n_total, dtype=bool)
        max_roll = _ROLL_MAX if mode == "round" else _GAME_MAX

        for step_i in range(max_roll):
            if stopped[:n_total].all():
                break
            if step_i == 0:
                a_np = init_a
                pk_np = init_pk
            else:
                alive = np.flatnonzero(~stopped[:n_total])
                if len(alive) == 0:
                    break
                a_np = np.zeros(vec.n, dtype=np.int32)
                pk_np = np.full((vec.n, 5), -1, dtype=np.int32)

                raw_t = torch.from_numpy(vec.obs_buffer[alive]).to(self.device)
                sel_t = torch.from_numpy(o["selection"][alive]).to(self.device)
                obs_t = torch.cat([raw_t, sel_t], dim=1)
                mask_t = torch.from_numpy(info["action_mask"][alive]).to(self.device)
                spec_t = torch.from_numpy(info["sel_spec"][alive]).to(self.device).long()
                hctx_np = info["hand_ctx"][alive]
                hctx_t = torch.from_numpy(hctx_np).to(self.device)

                a_sub, _, _, pk_sub, _, _ = self.model.act(
                    obs_t,
                    mask_t,
                    spec_t,
                    hctx_t,
                    hctx_np,
                    amp=self.amp,
                    pick_fn=self.net.pick_roll,
                    greedy=True,
                )
                apk = torch.cat([a_sub[:, None], pk_sub], dim=1).cpu().numpy()
                a_np[alive] = apk[:, 0]
                pk_np[alive] = np.ascontiguousarray(apk[:, 1:], dtype=np.int32)

            o, _, term, trunc, info = vec.step(a_np, pk_np)
            statuses = vec.game_statuses()
            done = term | trunc

            for i in np.flatnonzero(~stopped[:n_total]):
                if done[i]:
                    w = bool(info["won"][i])
                    won_flag[i] = w
                    if w:
                        last_frac[i] = 1.0
                    stopped[i] = True
                else:
                    st_name, _, _, chips, blind_chips, rwon, is_term = statuses[i]
                    if mode == "round":
                        if rwon or st_name != "SelectingHand":
                            won_flag[i] = True
                            last_frac[i] = 1.0
                            stopped[i] = True
                        elif blind_chips > 0:
                            last_frac[i] = min(1.0, float(chips / blind_chips))
                    else:
                        if rwon:
                            won_flag[i] = True
                            last_frac[i] = 1.0
                            stopped[i] = True
                        elif is_term:
                            won_flag[i] = False
                            stopped[i] = True
                        elif blind_chips > 0:
                            last_frac[i] = min(1.0, float(chips / blind_chips))

        out: list[list[tuple[bool, float]]] = []
        for ci in range(m):
            base = ci * w_n
            out.append([(bool(won_flag[base + wi]), float(last_frac[base + wi])) for wi in range(w_n)])
        return out

    def decide(
        self,
        env: BalatroEnv,
        info: dict[str, Any],
        *,
        game_id: int = 0,
        decision_id: int = 0,
    ) -> SearchDecision:
        """Selects `(action, picks)` with gated determinized lookahead when appropriate."""
        mask_np = info["action_mask"]
        legal_idxs = np.flatnonzero(mask_np)
        if len(legal_idxs) == 1:
            a0 = int(legal_idxs[0])
            if int(self.model.sel_vmap[a0].item()) < 0:
                return SearchDecision(a0, [], 1.0, float("nan"), f"1. {ACTIONS[a0]} 100% (forced)")

        st_name, ante, _, _, _, run_won, is_term = env.status()
        is_round = (
            st_name == "SelectingHand"
            and not is_term
            and ante >= self.min_ante
        )
        is_endgame = (
            self.endgame
            and not is_term
            and not run_won
            and self.eg_min_ante <= ante <= 8
            and (
                st_name in ("Shop", "Pack")
                or (st_name == "BlindSelect" and bool(mask_np[_REROLL_BOSS_ID]))
            )
        )

        (g_a, g_pks), conf, val, top3_str, cands = self._greedy_and_candidates(
            env, info, include_all_legal=is_endgame
        )
        if g_a == _REORDER_ID or (not is_round and not is_endgame):
            return SearchDecision(g_a, g_pks, conf, val, top3_str)

        mode = "round" if is_round else "endgame"
        gate_n = self.gate if is_round else self.eg_gate
        final_n = self.final if is_round else self.eg_final
        keep_n = self.keep if is_round else self.eg_keep

        if is_round:
            self.searches_round += 1
        else:
            self.searches_endgame += 1

        greedy_cand = (g_a, tuple(g_pks))
        if greedy_cand not in cands:
            cands.insert(0, greedy_cand)

        gate_seeds = [_world_seed(game_id, decision_id, wi, 0) for wi in range(gate_n)]
        g_only_res = self._rollout_candidates(env, [greedy_cand], gate_seeds, mode=mode)[0]
        g_clears = sum(1 for ok, _ in g_only_res if ok)

        if g_clears == gate_n or len(cands) <= 1:
            if is_round:
                self.gate_passes += 1
            return SearchDecision(
                g_a,
                g_pks,
                conf,
                val,
                top3_str,
                used_search=True,
                overrode_greedy=False,
                greedy_clears=g_clears,
                chosen_clears=g_clears,
                worlds=gate_n,
                note=f"gate {g_clears}/{gate_n}",
            )

        # Evaluate remaining candidates on exact same gate worlds
        other_cands = [c for c in cands if c != greedy_cand]
        other_res = self._rollout_candidates(env, other_cands, gate_seeds, mode=mode)

        scored: list[tuple[tuple[int, float], tuple[int, tuple[int, ...]]]] = []
        for c, res in zip(other_cands, other_res):
            cl = sum(1 for ok, _ in res if ok)
            fr = sum(f for _, f in res)
            if (is_round and cl >= g_clears) or (not is_round and cl > 0):
                scored.append(((cl, fr), c))
        scored.sort(key=lambda item: item[0], reverse=True)
        finalists = [greedy_cand] + [c for _, c in scored[:keep_n]]

        if len(finalists) <= 1:
            return SearchDecision(
                g_a,
                g_pks,
                conf,
                val,
                top3_str,
                used_search=True,
                overrode_greedy=False,
                greedy_clears=g_clears,
                chosen_clears=g_clears,
                worlds=gate_n,
                note=f"gate {g_clears}/{gate_n} (no rival)",
            )

        final_seeds = [_world_seed(game_id, decision_id, wi, 1) for wi in range(final_n)]
        fin_res = self._rollout_candidates(env, finalists, final_seeds, mode=mode)
        g_fin = fin_res[0]
        g_fin_wins = [float(ok) for ok, _ in g_fin]
        g_fin_clears = sum(1 for ok, _ in g_fin if ok)
        g_fin_frac = sum(fr for _, fr in g_fin)

        best_idx = 0
        best_clears = g_fin_clears
        best_frac = g_fin_frac

        if is_round:
            for i in range(1, len(finalists)):
                cl = sum(1 for ok, _ in fin_res[i] if ok)
                fr = sum(f for _, f in fin_res[i])
                if (cl, fr) > (best_clears, best_frac):
                    best_idx, best_clears, best_frac = i, cl, fr
            if best_idx != 0:
                self.overrides_round += 1
        else:
            best_p = _EG_ALPHA
            for i in range(1, len(finalists)):
                cand_wins = [float(ok) for ok, _ in fin_res[i]]
                p_val = _sign_test_p(cand_wins, g_fin_wins)
                if p_val < best_p:
                    cl = sum(1 for ok, _ in fin_res[i] if ok)
                    fr = sum(f for _, f in fin_res[i])
                    best_idx, best_clears, best_frac, best_p = i, cl, fr, p_val
            if best_idx != 0:
                self.overrides_endgame += 1

        chosen_a, chosen_pks = finalists[best_idx]
        return SearchDecision(
            int(chosen_a),
            list(chosen_pks),
            conf,
            val,
            top3_str,
            used_search=True,
            overrode_greedy=(best_idx != 0),
            greedy_clears=g_fin_clears,
            chosen_clears=best_clears,
            worlds=final_n,
            note=f"{mode} {g_fin_clears}/{final_n} -> {best_clears}/{final_n}",
        )


def evaluate_with_search(
    net,
    device: torch.device,
    *,
    episodes: int = 150,
    stake: int = 8,
    decks: Sequence[str] = DECKS,
    seed: int = 200_000,
    gate: int = 16,
    final: int = 32,
    samples: int = 12,
    endgame: bool = False,
    reorder_mask: bool = True,
    threads: int = 16,
    amp: bool = True,
) -> dict[str, Any]:
    """Benchmarks `Run95RoundSearch` across `episodes` full games (15 decks balanced)."""
    t0 = time.perf_counter()
    decks_list = list(decks)
    searcher = Run95RoundSearch(
        net,
        device,
        gate=gate,
        final=final,
        samples=samples,
        endgame=endgame,
        reorder_mask=reorder_mask,
        threads=threads,
        amp=amp,
    )
    env = BalatroEnv(
        deck=decks_list[0],
        stake=stake,
        max_steps=3000,
        endless_ante=8,
        reorder_mask=reorder_mask,
        obs_hide_face_down=True,
        disable_softlocks=True,
    )
    per_deck: dict[str, dict[str, float]] = {
        d: {"games": 0.0, "wins": 0.0, "ante_sum": 0.0, "blinds_sum": 0.0} for d in decks_list
    }
    try:
        for gi in range(episodes):
            dk = decks_list[gi % len(decks_list)]
            env.set_deck(dk, stake)
            _, info = env.reset(seed=int(seed) + gi)
            prev_round = 0
            ep_blinds = 0
            dec_id = 0
            while True:
                dec = searcher.decide(env, info, game_id=gi, decision_id=dec_id)
                dec_id += 1
                _, _, term, trunc, info = env.step((dec.action, dec.picks))
                rnd = int(info.get("round", prev_round))
                if rnd > prev_round:
                    ep_blinds += rnd - prev_round
                prev_round = rnd
                if term or trunc:
                    ds = per_deck[dk]
                    ds["games"] += 1.0
                    ds["wins"] += 1.0 if bool(info.get("won", False)) else 0.0
                    ds["ante_sum"] += float(info.get("ante", 1))
                    ds["blinds_sum"] += float(ep_blinds)
                    break
    finally:
        env.close()
        searcher.close()

    wins = int(sum(v["wins"] for v in per_deck.values()))
    games = int(sum(v["games"] for v in per_deck.values()))
    ante_sum = sum(v["ante_sum"] for v in per_deck.values())
    blinds_sum = sum(v["blinds_sum"] for v in per_deck.values())
    from .eval import wilson_ci

    wr, lo, hi = wilson_ci(wins, games)
    for d, v in per_deck.items():
        g = max(1.0, v["games"])
        per_deck[d] = {
            "games": v["games"],
            "wins": v["wins"],
            "win_rate": v["wins"] / g if v["games"] > 0 else 0.0,
            "mean_ante": v["ante_sum"] / g if v["games"] > 0 else 0.0,
            "mean_blinds": v["blinds_sum"] / g if v["games"] > 0 else 0.0,
        }
    return {
        "search_win": wr,
        "search_ci": (lo, hi),
        "search_ante": ante_sum / max(1, games),
        "search_blinds": blinds_sum / max(1, games),
        "search_games": games,
        "search_per_deck": per_deck,
        "searches_round": searcher.searches_round,
        "gate_passes": searcher.gate_passes,
        "overrides_round": searcher.overrides_round,
        "searches_endgame": searcher.searches_endgame,
        "overrides_endgame": searcher.overrides_endgame,
        "elapsed_sec": time.perf_counter() - t0,
    }
