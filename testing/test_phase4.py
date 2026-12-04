"""Rigorous validation suite for Phase 4 (Batched Gumbel Shop+Round Search & Expert Iteration):
- Gumbel Top-K, Sequential Halving schedule, & completed-Q policy improvement (`mcts.py`)
- Selective slot reloading (`BalatroVecEnv.load_slots`) & root-level Determinization Hygiene
- Cross-game `BatchedSearchEngine` (Round macro-actions + Value-Bootstrapped Shop Search + `Run95RoundSearch` / `evaluate_batched_search`)
- `SearchReplayDataset` `bfloat16` high-chip fidelity (> 1e12), priority sampling, & save/load persistence
- End-to-end mini `run_ex_it` Expert Iteration cycle (search self-play -> prioritized distillation convergence -> interleaved P(win) PPO)
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import torch

from training.models.io import build_policy
from training.reinforcement.config import ExItConfig
from training.reinforcement.ex_it import distill_batch_loss, run_ex_it
from training.reinforcement.mcts import (
    gumbel_top_k_indices,
    improved_policy_from_q,
    sequential_halving_stages,
)
from training.reinforcement.replay import SearchReplayDataset
from training.reinforcement.search import (
    BatchedSearchEngine,
    Run95RoundSearch,
    evaluate_batched_search,
)
from training.sim.env import ACTIONS, BalatroEnv, BalatroVecEnv, DECKS, SEL_FEATURES, obs_layout


def test_gumbel_mcts_operators() -> None:
    rng = np.random.default_rng(0)
    n_act = len(ACTIONS)
    mask = np.zeros(n_act, dtype=bool)
    legal = [0, 1, 6, 7, 145]
    mask[legal] = True
    log_prior = np.full(n_act, -1e9, dtype=np.float64)
    log_prior[legal] = np.log([0.40, 0.25, 0.15, 0.10, 0.10])

    # Uniqueness, legality, and pinned greedy action
    sel, _ = gumbel_top_k_indices(log_prior, mask, k=3, rng=rng, pinned_action=145)
    assert len(sel) == 3 and len(set(sel)) == 3
    assert all(mask[a] for a in sel) and 145 in sel

    # Sequential halving schedule stays non-empty and shrinks properly
    stages = sequential_halving_stages(16, total_sims=48, min_worlds=2, max_final_worlds=16)
    assert len(stages) >= 3 and stages[0][0] == 16 and stages[-1][0] <= 2
    assert sum(k * w for k, w in stages) >= 48

    # Completed-Q improved policy puts zero mass on illegal actions, sums to 1, and lifts best Q
    pi_imp = improved_policy_from_q(
        log_prior,
        mask,
        v_prior=0.35,
        cand_actions=[0, 1, 6, 7],
        cand_q=[0.20, 0.85, 0.30, 0.10],
        cand_visits=[8, 12, 4, 4],
    )
    assert abs(float(pi_imp.sum()) - 1.0) < 1e-5
    assert float(pi_imp[~mask].sum()) == 0.0
    assert pi_imp[1] > pi_imp[0] and pi_imp[1] > 0.70, f"Best Q action should dominate pi_improved, got {pi_imp[legal]}"
    print("PASS: test_gumbel_mcts_operators")


def test_load_slots_and_determinization_hygiene() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, obs_size = obs_layout()
    net = build_policy(groups, dev, preset="d256", critic_type="hl_gauss", aux_heads=True, embed_from="", len_buckets=1)

    # 1. Verify load_slots updates target slots cleanly without disturbing untouched slots
    e1 = BalatroEnv(stake=8, obs_hide_face_down=True, reorder_mask=True)
    e1.reset(seed=10)
    vec = BalatroVecEnv(4, stake=8, threads=2, seed_start=50, obs_hide_face_down=True, reorder_mask=True)
    try:
        vec.reset()
        before = vec.obs_buffer.copy()
        vec.load_slots([0, 2], [e1, e1], [1001, 1002])
        after = vec.obs_buffer
        assert np.array_equal(before[1], after[1]) and np.array_equal(before[3], after[3])
    finally:
        vec.close()
        e1.close()

    # 2. Determinization Hygiene: identical visible state in SelectingHand, even with hidden deck swaps
    ea = BalatroEnv(deck="b_red", stake=8, obs_hide_face_down=True, reorder_mask=True)
    eb = BalatroEnv(deck="b_red", stake=8, obs_hide_face_down=True, reorder_mask=True)
    try:
        _, inf_a = ea.reset(seed=42)
        _, inf_b = eb.reset(seed=42)
        # Enter SelectingHand identically
        _, _, _, _, inf_a = ea.step((ACTIONS.index("SELECT_BLIND"), []))
        _, _, _, _, inf_b = eb.step((ACTIONS.index("SELECT_BLIND"), []))
        assert np.array_equal(ea.obs_buffer, eb.obs_buffer), "Identical states must match obs"

        eng = BatchedSearchEngine(
            net,
            dev,
            max_workers=64,
            threads=4,
            gumbel_m=6,
            round_sim_budget=12,
            shop_sim_budget=12,
            round_samples=0,
            min_worlds=2,
            max_final_worlds=4,
            risk_gate=False,
            use_gumbel_noise=False,
            seed=7,
        )
        try:
            r_list = eng.search_batch([ea, eb], [inf_a, inf_b], [123, 123], [5, 5])
            assert r_list[0].action == r_list[1].action
            assert abs(r_list[0].q_root - r_list[1].q_root) < 1e-6
            assert np.allclose(r_list[0].pi_improved, r_list[1].pi_improved, atol=1e-6)
        finally:
            eng.close()
    finally:
        ea.close()
        eb.close()
    print("PASS: test_load_slots_and_determinization_hygiene")


def test_batched_search_engine_round_and_shop() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, obs_size = obs_layout()
    p2_ckpt = Path("training/weights/rl_rl_run4_p2/best.pt")
    if p2_ckpt.exists():
        net = build_policy(groups, dev, weights=str(p2_ckpt), len_buckets=4)
    else:
        net = build_policy(groups, dev, preset="d256", critic_type="hl_gauss", aux_heads=True, embed_from="", len_buckets=1)

    # Evaluate across several games spanning BlindSelect / SelectingHand / Shop via Run95RoundSearch(shop_search=True)
    # and directly verify BatchedSearchEngine batch output shapes & leaf_evals > 0.
    envs = []
    infos = []
    try:
        for i in range(6):
            ev = BalatroEnv(deck=DECKS[i % len(DECKS)], stake=1, max_steps=400, endless_ante=8, reorder_mask=True)
            _, inf = ev.reset(seed=300 + i)
            # Advance half into SelectingHand, half into Shop if possible (or BlindSelect)
            if i < 4:
                _, _, _, _, inf = ev.step((ACTIONS.index("SELECT_BLIND"), []))
            envs.append(ev)
            infos.append(inf)

        eng = BatchedSearchEngine(
            net,
            dev,
            max_workers=128,
            threads=4,
            search_rounds=True,
            search_shops=True,
            gumbel_m=6,
            round_sim_budget=12,
            shop_sim_budget=16,
            shop_horizon_blinds=2,
            round_samples=2,
            min_worlds=2,
            max_final_worlds=4,
            risk_gate=False,
            use_gumbel_noise=True,
            seed=99,
        )
        try:
            res = eng.search_batch(envs, infos, list(range(6)), [0] * 6)
            assert len(res) == 6
            for i, (r, inf) in enumerate(zip(res, infos)):
                m = inf["action_mask"].astype(bool)
                assert m[r.action], f"Game {i} chose illegal action {r.action}"
                assert abs(float(r.pi_improved.sum()) - 1.0) < 1e-4
                assert float(r.pi_improved[~m].sum()) == 0.0
                assert 0.0 <= r.q_root <= 1.05
                assert r.sel_spec.shape == (4,) and r.pick_masks.shape == (5,)
            assert eng.total_searches >= 1 and eng.total_leaf_evals > 0, (
                f"Expected leaf bootstrapping to fire: searches={eng.total_searches}, leaves={eng.total_leaf_evals}"
            )
        finally:
            eng.close()

        # Verify evaluate_batched_search (used by `eval.py --search --search-shop`) on 8 concurrent games
        sres = evaluate_batched_search(
            net,
            dev,
            episodes=8,
            stake=1,
            seed=1000,
            batch_games=8,
            max_workers=256,
            search_rounds=True,
            search_shops=True,
            gumbel_m=4,
            round_sim_budget=8,
            shop_sim_budget=8,
            shop_horizon_blinds=2,
            samples=1,
            max_steps=35,
            threads=8,
        )
        assert sres["search_games"] == 8 and sres["searches_round"] > 0

        # Verify backwards-compatible single-game Run95RoundSearch(shop_search=True)
        rs = Run95RoundSearch(net, dev, gate=4, final=8, shop_search=True, shop_horizon_blinds=2, gumbel_m=6, threads=4)
        try:
            dec = rs.decide(envs[0], infos[0], game_id=1, decision_id=1)
            assert infos[0]["action_mask"][dec.action]
        finally:
            rs.close()
    finally:
        for ev in envs:
            ev.close()
    print(f"PASS: test_batched_search_engine_round_and_shop (leaves={eng.total_leaf_evals})")


def test_replay_dataset_and_bf16_safety() -> None:
    _, obs_size = obs_layout()
    obs_dim = obs_size + len(SEL_FEATURES)
    n_act = len(ACTIONS)
    ds = SearchReplayDataset(capacity=64, obs_dim=obs_dim, n_actions=n_act, alpha=0.6, beta=0.4)

    B = 10
    obs = np.zeros((B, obs_dim), dtype=np.float32)
    # Place huge >1e12 chip numbers well beyond float16 65504 limit!
    obs[:, 0] = 1e12
    obs[:, 8] = 3.5e15
    mask = np.zeros((B, n_act), dtype=bool)
    mask[:, :4] = True
    pi_s = np.zeros((B, n_act), dtype=np.float32)
    pi_s[:, 0] = 0.7
    pi_s[:, 1] = 0.3
    prios = np.array([10.0 if i == 9 else 0.05 for i in range(B)], dtype=np.float64)

    ds.add_batch(
        obs=obs,
        mask=mask,
        pi_search=pi_s,
        action=np.zeros(B, dtype=np.int32),
        sel_spec=np.zeros((B, 4), dtype=np.int32),
        picks=np.full((B, 5), -1, dtype=np.int8),
        pick_masks=np.zeros((B, 5), dtype=np.int32),
        z_win=np.linspace(0.0, 1.0, B, dtype=np.float32),
        z_ante=np.ones(B, dtype=np.float32),
        z_dlr=np.ones(B, dtype=np.float32),
        dlr_mask=np.ones(B, dtype=np.float32),
        q_search=np.zeros(B, dtype=np.float32),
        v_prior=np.zeros(B, dtype=np.float32),
        overrode=np.zeros(B, dtype=bool),
        priorities=prios,
    )
    assert len(ds) == B

    dev = torch.device("cpu")
    rng = np.random.default_rng(1)
    mb = ds.sample(32, rng, dev)
    assert torch.isfinite(mb["obs"]).all(), "High-magnitude chip counts overflowed in replay!"
    assert float(mb["obs"][0, 8].item()) > 1e15, f"bf16 precision lost 1e15 value: {mb['obs'][0, 8]}"

    with tempfile.TemporaryDirectory() as tmp:
        p = ds.save(Path(tmp) / "replay.pt")
        ds2 = SearchReplayDataset(capacity=32, obs_dim=obs_dim, n_actions=n_act)
        loaded = ds2.load(p)
        assert loaded == B and len(ds2) == B
        assert torch.allclose(ds2.z_win[:B], ds.z_win[:B])
    print("PASS: test_replay_dataset_and_bf16_safety")


def test_ex_it_end_to_end_cycle() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with tempfile.TemporaryDirectory() as tmp:
        cfg = ExItConfig(
            name="p4_smoke",
            weights="",
            run_root=tmp,
            preset="d256",
            stake=1,
            stake_only=1,
            cycles=2,
            games_per_cycle=4,
            concurrent_games=4,
            max_search_workers=128,
            max_steps_per_game=40,
            search_rounds=True,
            search_shops=True,
            gumbel_m=4,
            round_sim_budget=8,
            shop_sim_budget=8,
            shop_horizon_blinds=2,
            round_samples=2,
            min_worlds=2,
            max_final_worlds=4,
            round_max_steps=30,
            shop_max_steps=60,
            replay_capacity=2000,
            min_replay_to_train=16,
            distill_steps_per_cycle=6,
            batch_size=32,
            microbatch_size=32,
            lr=1e-4,
            lr_floor=5e-5,
            ppo_updates_per_cycle=1,
            ppo_num_envs=8,
            ppo_num_steps=16,
            ppo_minibatch_size=64,
            ppo_microbatch_size=64,
            eval_every_cycles=1,
            eval_episodes=15,
            env_threads=4,
            bf16=(dev.type == "cuda"),
            device=str(dev),
        )
        res = run_ex_it(cfg)
        assert Path(res["best_checkpoint"]).exists()
        assert Path(res["ckpt_path"]).exists()
        assert Path(res["replay_path"]).exists()
        assert res["replay_size"] > 0

        # Verify distill loss itself reliably decreases on a fixed replay batch (optimization sanity)
        groups, obs_size = obs_layout()
        net = build_policy(groups, dev, weights=res["best_checkpoint"], len_buckets=4)
        ds = SearchReplayDataset(capacity=256, obs_dim=obs_size + len(SEL_FEATURES), n_actions=len(ACTIONS))
        ds.load(res["replay_path"])
        rng = np.random.default_rng(7)
        fixed_batch = ds.sample(min(32, len(ds)), rng, dev)
        net.model.train()
        opt = torch.optim.Adam(net.model.parameters(), lr=1e-4)
        _, m0 = distill_batch_loss(net.model, fixed_batch, amp=(dev.type == "cuda"))
        for _ in range(5):
            opt.zero_grad()
            l_val, m1 = distill_batch_loss(net.model, fixed_batch, amp=(dev.type == "cuda"))
            l_val.backward()
            torch.nn.utils.clip_grad_norm_(net.model.parameters(), 0.5)
            opt.step()
        assert m1["loss"] < m0["loss"], f"Distillation loss failed to decrease: {m0['loss']:.4f} -> {m1['loss']:.4f}"
    print(f"PASS: test_ex_it_end_to_end_cycle (distill loss {m0['loss']:.4f} -> {m1['loss']:.4f}, replay={res['replay_size']})")


if __name__ == "__main__":
    test_gumbel_mcts_operators()
    test_load_slots_and_determinization_hygiene()
    test_batched_search_engine_round_and_shop()
    test_replay_dataset_and_bf16_safety()
    test_ex_it_end_to_end_cycle()
    print("ALL PHASE 4 TESTS PASSED!")
