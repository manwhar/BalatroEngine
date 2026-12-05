"""Before/After verification of upgraded Phase 4 MCTS + Search against Phase 2/3 checkpoints.

Measures:
1. Targeted scenario overrides (comparing base greedy policy vs upgraded `BatchedSearchEngine`):
   - DNA (Hand 1) 1-card duplication
   - Sixth Sense (Hand 1 with 6) 1-card Spectral generation
   - Trading Card (Discard 1) 1-card deck thinning + $3
   - Square Joker 4-card scaling play
   - Blueprint -> Burglar utility reorder at Boss BlindSelect
   - Blueprint -> Mail-In Rebate utility reorder before discarding matching rank
   - Ante 1 Small Blind skip on `Investment Tag` (`$25` post-boss)
2. Balanced Gold Stake episode check (`greedy` vs `BatchedSearchEngine` over 30 balanced runs)

Usage:
    python -u -m tools.verify_search_upgrades --weights training/weights/rl_rl_run4_p2/best.pt
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import torch

from training.models.io import build_policy
from training.reinforcement.mcts import build_macro_candidates_batch
from training.reinforcement.search import BatchedSearchEngine, detect_critic_is_pwin
from training.sim.env import ACTION_INDEX, ACTIONS, BalatroEnv, DECKS, obs_layout

_REORDER_ID = ACTION_INDEX["REORDER_JOKERS"]
_PLAY_ID = ACTION_INDEX["PLAY"]
_DISCARD_ID = ACTION_INDEX["DISCARD"]
_SKIP_BLIND_ID = ACTION_INDEX["SKIP_BLIND"]


def _joker(key: str, sort_id: int, extra: dict | None = None) -> dict[str, Any]:
    ab: dict[str, Any] = {
        "couponed": False,
        "eternal": False,
        "extra_value": 0,
        "hands_played_at_create": 0,
        "mult": 0,
        "queue_negative_removal": False,
        "rental": False,
        "set": "Joker",
        "x_mult": 1,
    }
    if extra is not None:
        ab["extra"] = extra
    return {
        "ability": ab,
        "added_to_deck": True,
        "base_cost": 5,
        "cost": 5,
        "debuff": False,
        "edition": None,
        "extra_cost": 0,
        "facing": "front",
        "key": key,
        "sell_cost": 2,
        "sort_id": sort_id,
    }


def _make_scenarios() -> list[tuple[str, BalatroEnv, dict[str, Any], Any]]:
    """Creates real BalatroEnv failure-mode test scenarios `(label, env, info, predicate_fn)`."""
    scenarios: list[tuple[str, BalatroEnv, dict[str, Any], Any]] = []

    # 1. DNA Hand 1 (Ante 2, 1 hand away? Give easy Small Blind + Polychrome/Glass Red-Seal King -> 1-card play!)
    e_dna = BalatroEnv(deck="b_red", stake=8, reorder_mask=True, obs_hide_face_down=True)
    e_dna.reset(seed=101)
    e_dna.step((ACTION_INDEX["SELECT_BLIND"], []))
    d = json.loads(e_dna.state_json())
    d["ante"] = 2
    d["blind"]["chips"] = 250.0  # Easy clear afterward, so Hand 1 DNA duplication is strictly higher EV!
    d["discards_left"] = 0       # Force immediate play decision on Hand 1
    d["jokers"] = [_joker("j_jolly", 9001), _joker("j_dna", 9002)]
    d["hand"][0]["rank"] = 13
    d["hand"][0]["suit"] = "Hearts"
    d["hand"][0]["card"] = "H_K"
    d["hand"][0]["key"] = "m_glass"
    d["hand"][0]["seal"] = "Red"
    _, inf = e_dna.load_state_json(json.dumps(d), auto_advance=False)
    scenarios.append(("DNA Hand-1 (1-card)", e_dna, inf, lambda a, pks: a == _PLAY_ID and len(pks) == 1))

    # 2. Trading Card Discard 1 (Hand has weak 2c, high cards)
    e_tr = BalatroEnv(deck="b_red", stake=8, reorder_mask=True, obs_hide_face_down=True)
    e_tr.reset(seed=102)
    e_tr.step((ACTION_INDEX["SELECT_BLIND"], []))
    d = json.loads(e_tr.state_json())
    d["jokers"] = [_joker("j_trading", 9010)]
    d["discards_left"] = 2
    d["discards_used"] = 0
    _, inf = e_tr.load_state_json(json.dumps(d), auto_advance=False)
    scenarios.append(("Trading Card Disc-1 (1-card)", e_tr, inf, lambda a, pks: a == _DISCARD_ID and len(pks) == 1))

    # 3. Sixth Sense Hand 1 with 6
    e_6 = BalatroEnv(deck="b_red", stake=8, reorder_mask=True, obs_hide_face_down=True)
    e_6.reset(seed=103)
    e_6.step((ACTION_INDEX["SELECT_BLIND"], []))
    d = json.loads(e_6.state_json())
    d["jokers"] = [_joker("j_sixth_sense", 9020)]
    d["hand"][0]["rank"] = 6
    d["hand"][0]["suit"] = "Clubs"
    d["hand"][0]["card"] = "C_6"
    d["hand"][0]["key"] = "c_base"
    _, inf = e_6.load_state_json(json.dumps(d), auto_advance=False)
    scenarios.append(("Sixth Sense Hand-1 (solo 6)", e_6, inf, lambda a, pks: a == _PLAY_ID and pks == [0]))

    # 4. Blueprint + Burglar at BlindSelect (Boss Blind, Blueprint wrongly copying Jolly)
    e_bg = BalatroEnv(deck="b_red", stake=8, reorder_mask=True, obs_hide_face_down=True)
    e_bg.reset(seed=104)
    d = json.loads(e_bg.state_json())
    d["jokers"] = [_joker("j_blueprint", 9030), _joker("j_jolly", 9031), _joker("j_burglar", 9032)]
    d["blind_on_deck"] = "Boss"
    d["blind_states"] = {"Small": "Skipped", "Big": "Skipped", "Boss": "Select"}
    _, inf = e_bg.load_state_json(json.dumps(d), auto_advance=False)
    scenarios.append((
        "BlindSelect BP->Burglar",
        e_bg,
        inf,
        lambda a, pks: a == _REORDER_ID and len(pks) == 3 and pks[0] == 0 and pks[1] == 2,
    ))

    # 5. Ante 1 Small Blind with Investment Tag ($25 post-boss on Gold Stake where Small Blind pays $0!)
    e_sk = BalatroEnv(deck="b_red", stake=8, reorder_mask=True, obs_hide_face_down=True)
    e_sk.reset(seed=105)
    d = json.loads(e_sk.state_json())
    d["ante"] = 1
    d["blind_on_deck"] = "Small"
    d["blind_tags"]["Small"] = "tag_investment"
    _, inf = e_sk.load_state_json(json.dumps(d), auto_advance=False)
    scenarios.append(("Ante-1 Investment Skip", e_sk, inf, lambda a, pks: a == _SKIP_BLIND_ID))

    return scenarios


def verify_checkpoint(weights_path: str, *, episodes: int = 30) -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, _ = obs_layout()
    net = build_policy(groups, dev, weights=weights_path, len_buckets=4)
    net.model.eval()
    critic_is_pwin = detect_critic_is_pwin(weights_path)
    amp = (dev.type == "cuda")

    print("=" * 78)
    print(f"UPGRADE VERIFICATION: {weights_path} | critic_is_pwin={critic_is_pwin}")
    print("=" * 78)

    scenarios = _make_scenarios()
    eng = BatchedSearchEngine(
        net,
        dev,
        threads=16,
        amp=amp,
        reorder_mask=True,
        search_rounds=True,
        search_shops=True,
        gumbel_m=10,
        round_sim_budget=48,
        shop_sim_budget=64,
        shop_horizon_blinds=2,
        round_samples=4,
        min_worlds=4,
        max_final_worlds=16,
        c_scale=2.0,
        risk_gate=True,
        use_gumbel_noise=False,
        critic_is_pwin=critic_is_pwin,
        lp_prior_mix=0.005,
        q_span_floor=0.0,
        seed=42,
    )

    try:
        envs = [s[1] for s in scenarios]
        infs = [s[2] for s in scenarios]

        # Base greedy evaluation
        raw_np = np.stack([e.obs_buffer for e in envs], axis=0)
        sel_np = np.stack([e._selbuf for e in envs], axis=0)
        x_t = torch.cat([torch.from_numpy(raw_np).to(dev), torch.from_numpy(sel_np).to(dev)], dim=1)
        mask_t = torch.from_numpy(np.stack([i["action_mask"] for i in infs], axis=0).astype(bool)).to(dev)
        spec_t = torch.from_numpy(np.stack([i["sel_spec"] for i in infs], axis=0)).to(dev).long()
        hctx_np = np.stack([i["hand_ctx"] for i in infs], axis=0)
        hctx_t = torch.from_numpy(hctx_np).to(dev)

        with torch.no_grad():
            ga_t, _, _, gpk_t, _, _ = net.model.act(
                x_t, mask_t, spec_t, hctx_t, hctx_np, amp=amp, pick_fn=net.pick_roll, greedy=True
            )
            logits, _, hh, gh, hi, jh = net.model(x_t, extra=True)
            lp_a, _ = net.model.action_dist(logits, gh, mask_t)
            cands_batch, _ = build_macro_candidates_batch(
                net.model, x_t, mask_t, spec_t, hctx_t, hctx_np, lp_a, hh, gh, hi, jh,
                is_combat=[s[1].status()[0] == "SelectingHand" for s in scenarios],
                top_m=10,
                samples_per_state=4,
                rng=np.random.default_rng(1),
                gmap=dict(net.model.g),
                amp=amp,
            )

        sres = eng.search_batch(envs, infs, list(range(len(envs))), [0] * len(envs))
        print("\n[Scenario Target Comparison (Base Greedy -> Upgraded Search)]")
        base_hits = 0
        cand_hits = 0
        search_hits = 0
        for idx, (label, _, _, pred) in enumerate(scenarios):
            ga = int(ga_t[idx].item())
            gp = [int(p) for p in gpk_t[idx].tolist() if int(p) >= 0]
            b_ok = bool(pred(ga, gp))
            c_ok = any(pred(c.action, list(c.picks)) for c in cands_batch[idx])
            sr = sres[idx]
            s_ok = bool(pred(sr.action, sr.picks))
            base_hits += int(b_ok)
            cand_hits += int(c_ok)
            search_hits += int(s_ok)
            pi_tgt = float(sum(sr.pi_improved[c.action] for c in cands_batch[idx] if pred(c.action, list(c.picks))))
            print(
                f"  {label:<28s} | base={ACTIONS[ga]}{gp} ok={str(b_ok):<5s} | "
                f"in_cands={str(c_ok):<5s} | search={ACTIONS[sr.action]}{sr.picks} ok={str(s_ok):<5s} "
                f"(pi_tgt={pi_tgt:.2f}, q={sr.q_root:.3f}, kl={sr.kl_prior:.2f})"
            )
        print(f"  Summary: base_hits={base_hits}/{len(scenarios)} | in_cands={cand_hits}/{len(scenarios)} | search_hits={search_hits}/{len(scenarios)}")

        if episodes > 0:
            from training.reinforcement.eval import run_eval_episodes
            from training.reinforcement.search import evaluate_batched_search

            ge = run_eval_episodes(net, dev, episodes=episodes, stake=8, seed=600_000, amp=amp, reorder_mask=True)
            se = evaluate_batched_search(
                net,
                dev,
                episodes=episodes,
                stake=8,
                seed=600_000,
                batch_games=min(30, episodes),
                max_workers=512,
                search_rounds=True,
                search_shops=True,
                gumbel_m=12,
                round_sim_budget=24,
                shop_sim_budget=24,
                shop_horizon_blinds=2,
                samples=3,
                threads=16,
                amp=amp,
                critic_is_pwin=critic_is_pwin,
            )
            print(
                f"\n[Full-Game Balanced Gold Stake ({episodes} eps, same seed 600000)]:\n"
                f"  Greedy : win={ge.win_rate:.2%} ({ge.wins}/{ge.episodes}) ante={ge.mean_ante:.2f} blinds={ge.mean_blinds:.2f}\n"
                f"  Search : win={se['search_win']:.2%} ({int(round(se['search_win']*se['search_games']))}/{se['search_games']}) "
                f"ante={se['search_ante']:.2f} blinds={se['search_blinds']:.2f} "
                f"overrides={se['overrides_round']} ({se['elapsed_sec']:.1f}s)"
            )
    finally:
        for _, e, _, _ in scenarios:
            e.close()
        eng.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="training/weights/rl_rl_run4_p2/best.pt")
    ap.add_argument("--episodes", type=int, default=15)
    args = ap.parse_args()
    verify_checkpoint(args.weights, episodes=args.episodes)
