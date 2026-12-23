"""Resumable Sharded Hybrid Search Data Collector (Macro-Vine + CombatVine + Combat Anchors).

Uses the exact verified 71.67% Hybrid Search configuration (Macro-Vine A1-A8 with H=0
full rollouts on A7-A8 + bc_bu_macro_v2 proposer + blend50_base_v3 LCB critic +
selectively gated CombatVine K=16) and saves ONLY compact root tensors (`obs` in float16)
to resumable `shard_XXXX.pt` files.

Usage:
    python -u -m tools.collect_hybrid_shards \
      --games-per-shard 1000 --num-shards 6 --seed-start 400000 \
      --out-dir training/weights/hybrid_shards_g1
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

from training.models.critic import load_detached_critic
from training.models.io import build_policy
from training.reinforcement.search import detect_critic_is_pwin, evaluate_batched_search
from training.sim.env import DECKS, obs_layout

_MAX_MACRO_ARMS = 8
_MAX_COMBAT_ARMS = 6


class HybridRootRecorder:
    """Compact in-memory accumulator for Macro-Vine roots, CombatVine probes, and Combat anchors."""

    def __init__(
        self,
        *,
        anchor_prob: float = 0.05,
        rng_seed: int = 12345,
        max_macro_arms: int = _MAX_MACRO_ARMS,
        max_combat_arms: int = _MAX_COMBAT_ARMS,
    ) -> None:
        self.anchor_prob = float(anchor_prob)
        self.rng = np.random.default_rng(rng_seed)
        self.max_macro_arms = int(max_macro_arms)
        self.max_combat_arms = int(max_combat_arms)

        # Macro roots (lists of small per-root numpy arrays)
        self._m_gid: list[int] = []
        self._m_obs: list[np.ndarray] = []
        self._m_mask: list[np.ndarray] = []
        self._m_action: list[int] = []
        self._m_ca: list[np.ndarray] = []
        self._m_cq: list[np.ndarray] = []
        self._m_cp: list[np.ndarray] = []
        self._m_cv: list[np.ndarray] = []
        self._m_vp: list[float] = []
        self._m_ov: list[bool] = []
        self._m_indices_by_gid: dict[int, list[int]] = defaultdict(list)
        self._m_z_win: list[float] = []

        # CombatVine probes
        self._c_obs: list[np.ndarray] = []
        self._c_mask: list[np.ndarray] = []
        self._c_act: list[np.ndarray] = []
        self._c_picks: list[np.ndarray] = []
        self._c_specs: list[np.ndarray] = []
        self._c_pm: list[np.ndarray] = []
        self._c_qs: list[np.ndarray] = []
        self._c_valid: list[np.ndarray] = []
        self._c_ov: list[bool] = []
        self._c_margin: list[float] = []
        self._c_se: list[float] = []
        self._c_ante: list[int] = []
        self._c_best_idx: list[int] = []

        # Combat anchors (all Antes 1-8, including lethal)
        self._a_obs: list[np.ndarray] = []
        self._a_mask: list[np.ndarray] = []

    def record_macro_root(self, game_id: int, obs: np.ndarray, mask: np.ndarray, sres: Any, deck: str = "") -> None:
        del deck
        ca_raw = np.asarray(sres.cand_actions, dtype=np.int16)
        cq_raw = np.asarray(sres.cand_qs, dtype=np.float32)
        cp_raw = np.asarray(sres.cand_priors, dtype=np.float32)
        cv_raw = np.asarray(sres.cand_valid, dtype=bool)
        if int(cv_raw.sum()) < 2:
            return
        k_max = self.max_macro_arms
        ca = np.full((k_max,), -1, dtype=np.int16)
        cq = np.zeros((k_max,), dtype=np.float32)
        cp = np.zeros((k_max,), dtype=np.float32)
        cv = np.zeros((k_max,), dtype=bool)
        k = min(k_max, int(ca_raw.shape[0]))
        ca[:k] = ca_raw[:k]
        cq[:k] = cq_raw[:k]
        cp[:k] = cp_raw[:k]
        cv[:k] = cv_raw[:k]

        idx = len(self._m_obs)
        self._m_gid.append(int(game_id))
        self._m_obs.append(np.asarray(obs, dtype=np.float32).copy())
        self._m_mask.append(np.asarray(mask, dtype=bool).copy())
        self._m_action.append(int(sres.action))
        self._m_ca.append(ca)
        self._m_cq.append(cq)
        self._m_cp.append(cp)
        self._m_cv.append(cv)
        self._m_vp.append(float(sres.v_prior))
        self._m_ov.append(bool(sres.overrode_greedy))
        self._m_z_win.append(-1.0)
        self._m_indices_by_gid[int(game_id)].append(idx)

    def finish_game(self, game_id: int, won: float) -> None:
        idxs = self._m_indices_by_gid.pop(int(game_id), None)
        if idxs:
            w = float(won)
            for idx in idxs:
                self._m_z_win[idx] = w

    def record_combat_probe(self, game_id: int, pr: Any) -> None:
        del game_id
        n_arms = len(pr.arms)
        if n_arms < 2:
            return
        k_max = self.max_combat_arms
        act = np.full((k_max,), -1, dtype=np.int16)
        picks = np.full((k_max, 5), -1, dtype=np.int8)
        specs = np.zeros((k_max, 4), dtype=np.int16)
        pm = np.zeros((k_max, 5), dtype=np.int16)
        qs = np.zeros((k_max,), dtype=np.float32)
        valid = np.zeros((k_max,), dtype=bool)
        k = min(k_max, n_arms)
        for i in range(k):
            arm = pr.arms[i]
            act[i] = int(arm.action_id)
            p_arr = np.asarray(arm.picks, dtype=np.int8)
            np_len = min(5, int(p_arr.shape[0]))
            picks[i, :np_len] = p_arr[:np_len]
            specs[i] = np.asarray(arm.sel_spec, dtype=np.int16)[:4]
            pm[i] = np.asarray(arm.pick_mask, dtype=np.int16)[:5]
            qs[i] = float(pr.q_means[i])
            valid[i] = True
        self._c_obs.append(np.asarray(pr.root_obs, dtype=np.float32).copy())
        self._c_mask.append(np.asarray(pr.root_mask, dtype=bool).copy())
        self._c_act.append(act)
        self._c_picks.append(picks)
        self._c_specs.append(specs)
        self._c_pm.append(pm)
        self._c_qs.append(qs)
        self._c_valid.append(valid)
        self._c_ov.append(bool(pr.override))
        self._c_margin.append(float(pr.margin))
        self._c_se.append(float(pr.se_diff))
        self._c_ante.append(int(pr.ante))
        self._c_best_idx.append(int(pr.best_idx))

    def maybe_record_combat_anchor(self, game_id: int, obs: np.ndarray, mask: np.ndarray) -> None:
        del game_id
        if self.anchor_prob <= 0.0:
            return
        if self.rng.random() < self.anchor_prob:
            self._a_obs.append(np.asarray(obs, dtype=np.float32).copy())
            self._a_mask.append(np.asarray(mask, dtype=bool).copy())

    def to_payload(self, meta: dict[str, Any]) -> dict[str, Any]:
        macro: dict[str, torch.Tensor] = {}
        if self._m_obs:
            macro = {
                "obs": torch.from_numpy(np.stack(self._m_obs)),
                "mask": torch.from_numpy(np.stack(self._m_mask)),
                "action": torch.tensor(self._m_action, dtype=torch.int64),
                "cand_actions": torch.from_numpy(np.stack(self._m_ca)),
                "cand_qs": torch.from_numpy(np.stack(self._m_cq)),
                "cand_priors": torch.from_numpy(np.stack(self._m_cp)),
                "cand_valid": torch.from_numpy(np.stack(self._m_cv)),
                "v_prior": torch.tensor(self._m_vp, dtype=torch.float32),
                "overrode": torch.tensor(self._m_ov, dtype=torch.bool),
                "z_win": torch.tensor(self._m_z_win, dtype=torch.float32),
            }
        combat: dict[str, torch.Tensor] = {}
        if self._c_obs:
            combat = {
                "obs": torch.from_numpy(np.stack(self._c_obs)),
                "mask": torch.from_numpy(np.stack(self._c_mask)),
                "arm_actions": torch.from_numpy(np.stack(self._c_act)),
                "arm_picks": torch.from_numpy(np.stack(self._c_picks)),
                "arm_specs": torch.from_numpy(np.stack(self._c_specs)),
                "arm_pick_masks": torch.from_numpy(np.stack(self._c_pm)),
                "arm_qs": torch.from_numpy(np.stack(self._c_qs)),
                "arm_valid": torch.from_numpy(np.stack(self._c_valid)),
                "override": torch.tensor(self._c_ov, dtype=torch.bool),
                "margin": torch.tensor(self._c_margin, dtype=torch.float32),
                "se_diff": torch.tensor(self._c_se, dtype=torch.float32),
                "ante": torch.tensor(self._c_ante, dtype=torch.int8),
                "best_idx": torch.tensor(self._c_best_idx, dtype=torch.int16),
            }
        anchors: dict[str, torch.Tensor] = {}
        if self._a_obs:
            anchors = {
                "obs": torch.from_numpy(np.stack(self._a_obs)),
                "mask": torch.from_numpy(np.stack(self._a_mask)),
            }
        return {
            "meta": meta,
            "macro": macro,
            "combat": combat,
            "anchors": anchors,
        }

    def counts(self) -> dict[str, int]:
        return {
            "macro_roots": len(self._m_obs),
            "macro_ov": int(sum(self._m_ov)),
            "combat_roots": len(self._c_obs),
            "combat_ov": int(sum(self._c_ov)),
            "combat_anchors": len(self._a_obs),
        }


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description="Collect resumable compact Hybrid Search shards.")
    p.add_argument("--weights", default="training/weights/rl_mgt_dapo_v1/best.pt")
    p.add_argument("--proposer-weights", default="training/weights/bc_bu_macro_v2/best.pt")
    p.add_argument("--critic-weights", default="training/weights/critic_detached_v3/best.pt")
    p.add_argument("--critic-blend", type=float, default=0.5)
    p.add_argument("--critic-lcb-beta", type=float, default=0.5)
    p.add_argument("--games-per-shard", type=int, default=1000)
    p.add_argument("--num-shards", type=int, default=6)
    p.add_argument("--seed-start", type=int, default=400_000)
    p.add_argument("--stake", type=int, default=8)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--search-batch-games", type=int, default=128)
    p.add_argument("--anchor-prob", type=float, default=0.05)
    p.add_argument("--out-dir", default="training/weights/hybrid_shards_g1")
    p.add_argument("--no-compile", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = torch.device(args.device)
    amp = bool(dev.type == "cuda")
    groups, _ = obs_layout()
    use_compile = bool((not args.no_compile) and dev.type == "cuda")

    pending = [si for si in range(args.num_shards) if not (out_dir / f"shard_{si:04d}.pt").exists()]
    if not pending:
        print(f"[CollectHybrid] All {args.num_shards} shards already exist in {out_dir}. Nothing to do.", flush=True)
        return

    print(
        f"[CollectHybrid] Loading policy={args.weights} proposer={args.proposer_weights} "
        f"critic={args.critic_weights} (blend={args.critic_blend}, lcb={args.critic_lcb_beta}) compile={use_compile}",
        flush=True,
    )
    net = build_policy(groups, dev, weights=args.weights, len_buckets=4, compile_model=use_compile)
    proposer_model = None
    if args.proposer_weights:
        proposer_net = build_policy(groups, dev, weights=args.proposer_weights, len_buckets=4, compile_model=False)
        proposer_model = proposer_net.model
        proposer_model.eval()
    if args.critic_weights:
        dc = load_detached_critic(args.critic_weights, device=dev)
        net.model._detached_critic = dc
        net.model._detached_critic_blend = float(args.critic_blend)
        net.model._detached_critic_lcb_beta = float(args.critic_lcb_beta)
        print(
            f"[CollectHybrid] Loaded DetachedEnsembleCritic ({dc.n_folds} folds, h={dc.hidden}, d_ctx={dc.d_ctx}, blend={args.critic_blend:.2f})",
            flush=True,
        )
    critic_is_pwin = detect_critic_is_pwin(args.weights)
    print(f"[CollectHybrid] critic_is_pwin={critic_is_pwin} | pending shards={pending}", flush=True)

    t_all = time.perf_counter()
    completed_now = 0
    for si in pending:
        shard_path = out_dir / f"shard_{si:04d}.pt"
        tmp_path = out_dir / f"shard_{si:04d}.pt.tmp"
        shard_seed = int(args.seed_start) + si * int(args.games_per_shard)
        rec = HybridRootRecorder(anchor_prob=args.anchor_prob, rng_seed=shard_seed + 777)
        t_s = time.perf_counter()
        print(
            f"\n[CollectHybrid] === Shard {si + 1}/{args.num_shards} ({shard_path.name}) "
            f"games={args.games_per_shard} seed={shard_seed} ===",
            flush=True,
        )
        res = evaluate_batched_search(
            net,
            dev,
            episodes=int(args.games_per_shard),
            stake=int(args.stake),
            decks=DECKS,
            seed=shard_seed,
            threads=int(args.threads),
            batch_games=int(args.search_batch_games),
            amp=amp,
            reorder_mask=True,
            search_rounds=False,
            search_shops=False,
            critic_is_pwin=critic_is_pwin,
            critic_fold_models=None,
            critic_lcb_beta=float(args.critic_lcb_beta),
            macro_vine_search=True,
            macro_search_max_ante=8,
            macro_search_full_ante=7,
            macro_search_arms=4,
            macro_search_stage1_worlds=8,
            macro_search_worlds=32,
            macro_search_horizon_antes=1,
            macro_search_ent_thresh=0.70,
            macro_search_min_margin=0.03,
            macro_search_se_mult=1.0,
            macro_search_max_per_game=12,
            proposer_model=proposer_model,
            combat_vine_search=True,
            combat_vine_max_ante=3,
            combat_vine_worlds=16,
            combat_vine_only_hard=True,
            root_recorder=rec,
        )
        dt_s = time.perf_counter() - t_s
        cnt = rec.counts()
        bb_wr = float(res["search_per_deck"].get("b_black", {}).get("win_rate", 0.0))
        meta = {
            "shard_idx": si,
            "seed": shard_seed,
            "games": int(args.games_per_shard),
            "weights": args.weights,
            "proposer_weights": args.proposer_weights,
            "critic_weights": args.critic_weights,
            "search_win": float(res["search_win"]),
            "search_ante": float(res["search_ante"]),
            "search_blinds": float(res["search_blinds"]),
            "b_black_win": bb_wr,
            "skip_rate": float(res["skip_rate"]),
            "elapsed_sec": dt_s,
            "sec_per_game": dt_s / max(1, int(args.games_per_shard)),
            **cnt,
        }
        payload = rec.to_payload(meta)
        torch.save(payload, tmp_path)
        tmp_path.replace(shard_path)
        sz_mb = shard_path.stat().st_size / (1024 * 1024)
        completed_now += 1
        avg_s = (time.perf_counter() - t_all) / completed_now
        rem_shards = len(pending) - completed_now
        eta_min = (avg_s * rem_shards) / 60.0
        print(
            f"[CollectHybrid] Saved {shard_path.name} ({sz_mb:.1f} MB) | "
            f"win={meta['search_win']:.2%} ante={meta['search_ante']:.2f} b_black={bb_wr:.1%} skip={meta['skip_rate']:.2%} | "
            f"macro={cnt['macro_roots']}(ov={cnt['macro_ov']}) combat={cnt['combat_roots']}(ov={cnt['combat_ov']}) anch={cnt['combat_anchors']} | "
            f"{meta['sec_per_game']:.2f}s/g | ETA={eta_min:.1f}m",
            flush=True,
        )
        # Write live summary json
        metas = []
        for sj in sorted(out_dir.glob("shard_*.pt")):
            if sj == shard_path:
                metas.append(meta)
            else:
                try:
                    sd = torch.load(sj, map_location="cpu", weights_only=False)
                    metas.append(sd.get("meta", {}))
                    del sd
                except Exception:
                    pass
        (out_dir / "summary.json").write_text(json.dumps(metas, indent=2), encoding="utf-8")
        del rec, payload
        gc.collect()


if __name__ == "__main__":
    main()
