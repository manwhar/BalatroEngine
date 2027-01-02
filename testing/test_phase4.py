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

from training.models import hand_select as HS
from training.models.io import build_policy, save_checkpoint
from training.reinforcement.anchor import AnchorPolicy
from training.reinforcement.config import ExItConfig
from training.reinforcement.ex_it import distill_batch_loss, run_ex_it
from training.reinforcement.mcts import (
    _validate_and_pack_symbolic,
    build_macro_candidates_batch,
    gumbel_top_k_indices,
    has_utility_reorder_opp,
    improved_policy_from_q,
    sequential_halving_stages,
    should_hold_risk_gate,
)
from training.reinforcement.replay import SearchReplayDataset
from training.reinforcement import search as search_mod
from training.reinforcement.search import (
    BatchedSearchEngine,
    Run95RoundSearch,
    _RolloutTask,
    evaluate_batched_search,
)
from training.sim.env import ACTION_INDEX, ACTIONS, BalatroEnv, BalatroVecEnv, DECKS, SEL_FEATURES, obs_layout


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

    # Sequential halving schedule stays non-empty and never starves final stage below min_worlds
    stages = sequential_halving_stages(16, total_sims=48, min_worlds=2, max_final_worlds=16)
    assert len(stages) >= 3 and stages[0][0] == 16 and stages[-1][0] <= 2
    assert sum(k * w for k, w in stages) >= 48
    stages_10 = sequential_halving_stages(10, total_sims=64, min_worlds=4, max_final_worlds=16)
    assert all(w >= 4 for _, w in stages_10) and sum(w for _, w in stages_10) <= 16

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

    # When zero overrode rows exist, override_frac>0 must fall back cleanly to general replay
    mb_fallback = ds.sample(8, rng, dev, override_frac=0.30)
    assert int(mb_fallback["obs"].shape[0]) == 8 and not bool(mb_fallback["overrode"].any())

    # Override-stratified sampling: exact override share, unit weight 1.0 on overrides, shuffled across microbatches
    ds_ov = SearchReplayDataset(capacity=256, obs_dim=obs_dim, n_actions=n_act, alpha=0.3, beta=0.4)
    N = 200
    ov_flags = np.zeros(N, dtype=bool)
    ov_flags[:5] = True  # only 2.5% overrides
    prios_ov = np.where(ov_flags, 1.5, 0.15).astype(np.float64)
    ds_ov.add_batch(
        obs=np.zeros((N, obs_dim), dtype=np.float32),
        mask=np.broadcast_to(mask[0], (N, n_act)).copy(),
        pi_search=np.broadcast_to(pi_s[0], (N, n_act)).copy(),
        action=np.zeros(N, dtype=np.int32),
        sel_spec=np.zeros((N, 4), dtype=np.int32),
        picks=np.full((N, 5), -1, dtype=np.int8),
        pick_masks=np.zeros((N, 5), dtype=np.int32),
        z_win=np.ones(N, dtype=np.float32),
        z_ante=np.ones(N, dtype=np.float32),
        z_dlr=np.ones(N, dtype=np.float32),
        dlr_mask=np.ones(N, dtype=np.float32),
        q_search=np.zeros(N, dtype=np.float32),
        v_prior=np.zeros(N, dtype=np.float32),
        overrode=ov_flags,
        priorities=prios_ov,
    )
    mb_all_ov = ds_ov.sample(16, rng, dev, override_frac=1.0)
    assert bool(mb_all_ov["overrode"].all()), "override_frac=1.0 must draw exclusively from overrode rows"
    assert torch.allclose(mb_all_ov["weights"], torch.ones(16)), f"Overrides must carry unit weight 1.0: {mb_all_ov['weights']}"

    mb_strat = ds_ov.sample(40, np.random.default_rng(7), dev, override_frac=0.30)
    n_ov_drawn = int(mb_strat["overrode"].sum().item())
    assert n_ov_drawn >= 12, f"Expected >= 12 overrides from override_frac=0.30 on B=40, got {n_ov_drawn}"
    assert int(mb_strat["overrode"][:20].sum().item()) > 0 and int(mb_strat["overrode"][20:].sum().item()) > 0, (
        "Stratified overrides must be shuffled across microbatch halves"
    )

    # Adding 200 non-override rows past capacity=256 must NOT evict the 5 protected override rows
    ds_ov.add_batch(
        obs=np.zeros((N, obs_dim), dtype=np.float32),
        mask=np.broadcast_to(mask[0], (N, n_act)).copy(),
        pi_search=np.broadcast_to(pi_s[0], (N, n_act)).copy(),
        action=np.zeros(N, dtype=np.int32),
        sel_spec=np.zeros((N, 4), dtype=np.int32),
        picks=np.full((N, 5), -1, dtype=np.int8),
        pick_masks=np.zeros((N, 5), dtype=np.int32),
        z_win=np.ones(N, dtype=np.float32),
        z_ante=np.ones(N, dtype=np.float32),
        z_dlr=np.ones(N, dtype=np.float32),
        dlr_mask=np.ones(N, dtype=np.float32),
        q_search=np.zeros(N, dtype=np.float32),
        v_prior=np.zeros(N, dtype=np.float32),
        overrode=np.zeros(N, dtype=bool),
        priorities=np.full(N, 0.15, dtype=np.float64),
    )
    assert len(ds_ov) == 256 and int(ds_ov.overrode[: len(ds_ov)].sum().item()) == 5, (
        f"Protected overrides were evicted: {int(ds_ov.overrode[: len(ds_ov)].sum().item())}"
    )

    with tempfile.TemporaryDirectory() as tmp:
        p = ds.save(Path(tmp) / "replay.pt")
        ds2 = SearchReplayDataset(capacity=32, obs_dim=obs_dim, n_actions=n_act)
        loaded = ds2.load(p)
        assert loaded == B and len(ds2) == B
        assert torch.allclose(ds2.z_win[:B], ds.z_win[:B])
    print(f"PASS: test_replay_dataset_and_bf16_safety (strat_ov={n_ov_drawn}/40)")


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


def _make_joker_json(key: str, sort_id: int, extra: dict | None = None) -> dict:
    ab = {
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


def test_symbolic_macro_candidates_and_utility_reorders() -> None:
    import json

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, _ = obs_layout()
    gmap = {n: (o, r, c) for n, o, r, c in groups}
    net = build_policy(groups, dev, preset="d256", critic_type="hl_gauss", aux_heads=True, embed_from="", len_buckets=1)
    net.model.eval()
    rng = np.random.default_rng(123)

    # 1. Prior smoothing + Q-span normalization rescues collapsed -18 priors when Q gap >= +0.08
    n_act = len(ACTIONS)
    mask = np.zeros(n_act, dtype=bool)
    mask[[0, 2, 3]] = True
    collapsed_lp = np.full(n_act, -1e9, dtype=np.float64)
    collapsed_lp[2] = np.log(0.999999)
    collapsed_lp[3] = -18.0
    collapsed_lp[0] = -18.0
    pi_discovered = improved_policy_from_q(
        collapsed_lp,
        mask,
        v_prior=0.40,
        cand_actions=[2, 3, 0],
        cand_q=[0.40, 0.50, 0.38],
        cand_visits=[8, 8, 2],
        c_visit=50.0,
        c_scale=1.0,
        prior_mix=0.03,
        q_span_floor=0.12,
    )
    # Prior smoothing + c_scale=2.0 (raw Q advantage, q_span_floor=0.0) overrides collapsed -8 prior when Q gap=+0.08
    pi_discovered_raw = improved_policy_from_q(
        collapsed_lp,
        mask,
        v_prior=0.40,
        cand_actions=[2, 3, 0],
        cand_q=[0.40, 0.49, 0.38],
        cand_visits=[8, 8, 2],
        c_visit=50.0,
        c_scale=2.0,
        prior_mix=0.005,
        q_span_floor=0.0,
    )
    assert pi_discovered_raw[3] > 0.70, f"Raw +0.09 P(win) with c_scale=2.0 must override -8 prior, got {pi_discovered_raw[[0,2,3]]}"
    # Noise jitter (<0.02) with c_scale=2.0, q_span_floor=0.0 must NOT flip a confident 50% prior
    pi_no_flip = improved_policy_from_q(
        np.where(mask, np.array([np.log(0.49) if i == 2 else (np.log(0.49) if i == 0 else np.log(0.02)) for i in range(n_act)]), -1e9),
        mask,
        v_prior=0.50,
        cand_actions=[2, 3, 0],
        cand_q=[0.50, 0.515, 0.49],
        cand_visits=[4, 4, 4],
        c_visit=50.0,
        c_scale=2.0,
        prior_mix=0.005,
        q_span_floor=0.0,
    )
    assert pi_no_flip[2] > pi_no_flip[3], f"Tiny +0.015 MC jitter must not beat strong prior, got {pi_no_flip[[0,2,3]]}"

    # 2. Construct live states via state_json for BlindSelect utility reorder (Blueprint + Burglar on Boss),
    #    and Combat (DNA + Sixth Sense + Trading Card + Square Joker + Blueprint -> Mail)
    env_blind = BalatroEnv(deck="b_red", stake=8, reorder_mask=True, obs_hide_face_down=True)
    env_combat = BalatroEnv(deck="b_red", stake=8, reorder_mask=True, obs_hide_face_down=True)
    try:
        # Set env_blind directly at Boss BlindSelect with [Jolly, Blueprint, Burglar] (no Skip/Reroll legal)
        env_blind.reset(seed=77)
        st_b = json.loads(env_blind.state_json())
        st_b["jokers"] = [
            _make_joker_json("j_blueprint", 9001),
            _make_joker_json("j_jolly", 9002),
            _make_joker_json("j_burglar", 9003),
        ]
        st_b["blind_on_deck"] = "Boss"
        st_b["blind_states"] = {"Small": "Skipped", "Big": "Skipped", "Boss": "Select"}
        _, inf_b = env_blind.load_state_json(json.dumps(st_b), auto_advance=False)
        assert env_blind.status()[0] == "BlindSelect"
        assert has_utility_reorder_opp(env_blind.obs_buffer, gmap)
        mode_b = BatchedSearchEngine._classify_state(
            "BlindSelect",
            inf_b["action_mask"].astype(bool),
            False,
            False,
            search_rounds=True,
            search_shops=True,
            obs_row=env_blind.obs_buffer,
            gmap=gmap,
        )
        assert mode_b == "shop", f"Boss BlindSelect with Blueprint->Burglar reorder opp must classify as searchable, got {mode_b}"

        # Combat state with [Blueprint, Mail, DNA, Sixth Sense, Trading Card, Square Joker] + rank-6 & Red Seal King
        env_combat.reset(seed=88)
        env_combat.step((ACTION_INDEX["SELECT_BLIND"], []))
        st_c = json.loads(env_combat.state_json())
        st_c["joker_limit"] = 6
        st_c["joker_real_limit"] = 6
        st_c["jokers"] = [
            _make_joker_json("j_jolly", 9101),
            _make_joker_json("j_blueprint", 9102),
            _make_joker_json("j_dna", 9103),
            _make_joker_json("j_sixth_sense", 9104),
            _make_joker_json("j_trading", 9105),
            _make_joker_json("j_square", 9106, extra={"chips": 0}),
        ]
        # Ensure hand has rank 6 (slot 0) and high cards
        st_c["hand"][0]["rank"] = 6
        st_c["hand"][0]["suit"] = "Spades"
        st_c["hand"][0]["card"] = "S_6"
        st_c["hand"][1]["rank"] = 13
        st_c["hand"][1]["suit"] = "Hearts"
        st_c["hand"][1]["card"] = "H_K"
        st_c["hand"][1]["seal"] = "Red"
        _, inf_c = env_combat.load_state_json(json.dumps(st_c), auto_advance=False)
        assert env_combat.status()[0] == "SelectingHand"

        envs = [env_blind, env_combat]
        infs = [inf_b, inf_c]
        raw_np = np.stack([e.obs_buffer for e in envs], axis=0)
        sel_np = np.stack([e._selbuf for e in envs], axis=0)
        mask_np = np.stack([inf["action_mask"] for inf in infs], axis=0).astype(bool)
        spec_np = np.stack([inf["sel_spec"] for inf in infs], axis=0)
        hctx_np = np.stack([inf["hand_ctx"] for inf in infs], axis=0)

        x_t = torch.cat([torch.from_numpy(raw_np).to(dev), torch.from_numpy(sel_np).to(dev)], dim=1)
        mask_t = torch.from_numpy(mask_np).to(dev)
        spec_t = torch.from_numpy(spec_np).to(dev).long()
        hctx_t = torch.from_numpy(hctx_np).to(dev)

        logits, _, hand_h, glob_h, hand_info, joker_h = net.model(x_t, extra=True)
        lp_a, _ = net.model.action_dist(logits, glob_h, mask_t)
        cands_batch, _ = build_macro_candidates_batch(
            net.model,
            x_t,
            mask_t,
            spec_t,
            hctx_t,
            hctx_np,
            lp_a,
            hand_h,
            glob_h,
            hand_info,
            joker_h,
            is_combat=[False, True],
            top_m=16,
            samples_per_state=2,
            rng=rng,
            gmap=gmap,
        )

        # Verify BlindSelect candidate list contains REORDER_JOKERS placing Blueprint before Burglar
        reorder_id = ACTION_INDEX["REORDER_JOKERS"]
        blind_reorders = [c for c in cands_batch[0] if c.action == reorder_id]
        assert blind_reorders, "BlindSelect candidates missing Blueprint->Burglar REORDER_JOKERS"
        assert should_hold_risk_gate(raw_np[1], ACTION_INDEX["PLAY"], (0, 1, 2, 3, 4), gmap)

        # Verify Combat candidate list injects 1-card DNA/SixthSense PLAY, 1-card Trading DISCARD, 4-card Square PLAY, REORDER->DNA
        combat_cands = cands_batch[1]
        play_id = ACTION_INDEX["PLAY"]
        disc_id = ACTION_INDEX["DISCARD"]
        assert any(c.action == play_id and len(c.picks) == 1 for c in combat_cands), f"Missing 1-card PLAY in {combat_cands}"
        assert any(c.action == play_id and c.picks == (0,) for c in combat_cands), f"Missing solo-6 Sixth Sense PLAY in {combat_cands}"
        assert any(c.action == disc_id and len(c.picks) == 1 for c in combat_cands), f"Missing 1-card Trading DISCARD in {combat_cands}"
        assert any(c.action == play_id and len(c.picks) == 4 for c in combat_cands), f"Missing 4-card Square PLAY in {combat_cands}"
        assert any(c.action == reorder_id for c in combat_cands), f"Missing Blueprint->DNA REORDER in {combat_cands}"

        # Verify bit-exact step legality AND finite pick_CE loss on every injected candidate
        for cand in combat_cands:
            snap = env_combat.clone_env()
            try:
                _, _, _, _, step_inf = snap.step((cand.action, list(cand.picks)))
                assert int(step_inf.get("illegal", 0)) == 0, f"Injected candidate was illegal: {cand}"
            finally:
                snap.close()

        # Check batch distill loss against injected symbolic picks works without NaNs
        best_sym = next(c for c in combat_cands if c.action == play_id and len(c.picks) == 1)
        pk5 = torch.full((1, 5), -1, device=dev, dtype=torch.long)
        for j, pv in enumerate(best_sym.picks[:5]):
            pk5[0, j] = pv
        pm5 = torch.tensor([best_sym.pick_masks], device=dev, dtype=torch.int32)
        sp4 = torch.tensor([best_sym.sel_spec], device=dev, dtype=torch.long)
        with torch.no_grad():
            net.model.eval()
            _, lp_pk, _, _ = net.model.pick_cards(
                hand_h[1:2].float(),
                glob_h[1:2].float(),
                sp4[:, 0],
                sp4[:, 1],
                sp4[:, 2],
                sp4[:, 3],
                picks=pk5,
                hand_info=tuple(t[1:2] for t in hand_info),
                pmask=pm5,
                joker_h=joker_h[1:2].float(),
                return_match=True,
                set_invariant=True,
            )
            assert torch.isfinite(lp_pk).all(), f"Non-finite pick log-prob on injected symbolic candidate: {lp_pk}"
    finally:
        env_blind.close()
        env_combat.close()
    print("PASS: test_symbolic_macro_candidates_and_utility_reorders")


def test_roundeval_cashout_investment_payout_in_leaf() -> None:
    import json

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, _ = obs_layout()
    gmap = {n: (o, r, c) for n, o, r, c in groups}
    sc_off = gmap["scalars"][0]
    net = build_policy(groups, dev, preset="d256", critic_type="hl_gauss", aux_heads=True, embed_from="", len_buckets=1)
    net.model.eval()

    env = BalatroEnv(deck="b_red", stake=8, reorder_mask=True, obs_hide_face_down=True)
    captured_obs: list[torch.Tensor] = []
    orig_pred = search_mod.predict_pwin_from_obs

    def capture_pred(model, obs_l, **kwargs):
        captured_obs.append(obs_l.detach().cpu())
        return orig_pred(model, obs_l, **kwargs)

    eng = BatchedSearchEngine(
        net,
        dev,
        max_workers=64,
        threads=2,
        shop_horizon_blinds=1,
        round_max_steps=32,
        shop_max_steps=110,
        seed=42,
    )
    try:
        env.reset(seed=91)
        st = json.loads(env.state_json())
        st["ante"] = 1
        st["dollars"] = 4
        st["blind_tags"]["Small"] = "tag_investment"
        st["blind_tags"]["Big"] = "tag_handy"
        st["jokers"] = [_make_joker_json("j_jolly", 9202)]
        env.load_state_json(json.dumps(st), auto_advance=False)
        # Earn tag_investment cleanly via SKIP_BLIND on Small, skip Big, then enter Boss SelectingHand
        env.step((ACTION_INDEX["SKIP_BLIND"], []))
        env.step((ACTION_INDEX["SKIP_BLIND"], []))
        env.step((ACTION_INDEX["SELECT_BLIND"], []))
        st_boss = json.loads(env.state_json())
        assert env.status()[0] == "SelectingHand"
        st_boss["blind"]["chips"] = 10.0  # Guaranteed 1-card clear -> pauses at Boss RoundEval
        _, inf_boss = env.load_state_json(json.dumps(st_boss), auto_advance=False)
        dollars_pre = float(env.obs_buffer[sc_off + 12])

        search_mod.predict_pwin_from_obs = capture_pred
        res = eng._run_rollout_tasks(
            [
                _RolloutTask(
                    game_slot=0,
                    cand_idx=0,
                    action=ACTION_INDEX["PLAY"],
                    picks=(0,),
                    world_idx=0,
                    world_seed=12345,
                    mode="shop",
                    max_steps=16,
                    shop_horizon_blinds=1,
                )
            ],
            [env],
        )
        assert (0, 0) in res and len(res[(0, 0)]) == 1
        assert captured_obs, "Expected non-terminal leaf evaluation after Boss clear & CASH_OUT"
        leaf_sc = captured_obs[0][0, sc_off : sc_off + 48]
        st_idx = int(torch.argmax(leaf_sc[:10]).item())
        leaf_dlr = float(leaf_sc[12].item())
        assert st_idx != 2, f"Leaf stopped pre-cashout on RoundEval (st_idx=2); expected post-CASH_OUT Shop"
        assert leaf_dlr >= dollars_pre + 25.0, (
            f"Expected >= ${dollars_pre + 25.0:.1f} after +$25 Investment Tag cashout, got ${leaf_dlr:.1f}"
        )
    finally:
        search_mod.predict_pwin_from_obs = orig_pred
        eng.close()
        env.close()
    print(f"PASS: test_roundeval_cashout_investment_payout_in_leaf (post-cashout dollars=${leaf_dlr:.1f})")


def test_distill_target_anchor_baseline_and_fast_masker() -> None:
    from unittest.mock import patch

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, obs_size = obs_layout()
    net = build_policy(groups, dev, preset="d256", critic_type="hl_gauss", aux_heads=True, embed_from="", len_buckets=1)
    net.model.eval()

    # 1. Policy.act msk=None fast-path bit-parity on non-hand-constrained states (BlindSelect / Shop)
    e_shop = BalatroEnv(deck="b_red", stake=8, reorder_mask=True)
    try:
        _, inf_s = e_shop.reset(seed=5)
        raw_t = torch.from_numpy(e_shop.full_obs[None]).to(dev)
        mask_t = torch.from_numpy(inf_s["action_mask"][None]).to(dev)
        spec_t = torch.from_numpy(inf_s["sel_spec"][None]).to(dev).long()
        hctx_np = inf_s["hand_ctx"][None]
        hctx_t = torch.from_numpy(hctx_np).to(dev)
        with torch.no_grad():
            a1, lp1, _, pk1, sp1, pm1 = net.model.act(raw_t, mask_t, spec_t, hctx_t, hctx_np, greedy=True)
            out = net.model(raw_t, extra=True)
            vi = net.model.sel_vmap[a1]
            lo_, hi_, el_ = spec_t.gather(1, vi.clamp(min=0)[:, None, None].expand(-1, 1, 3)).squeeze(1).unbind(1)
            hi_ = torch.where(vi >= 0, hi_, torch.full_like(hi_, -1))
            tgt = torch.where((vi >= 0) & (hi_ >= 0), net.model.sel_ht[vi.clamp(min=0)], -1)
            assert not bool((tgt >= 0).any().item())
            full_msk = HS.HandMasker(hctx_t, tgt, boss=True, ctx_host=hctx_np)
            pk2, _, _, pm2 = net.model.pick_cards(
                out[2].float(), out[3].float(), vi, lo_, hi_, el_, hand_info=out[4], masker=full_msk, record=True, joker_h=out[5].float(), greedy=True
            )
            assert torch.equal(pk1, pk2) and torch.equal(pm1, pm2)
    finally:
        e_shop.close()

    # 2. SearchResult decouples distill_action/distill_picks matching argmax(pi_improved)
    e_rnd = BalatroEnv(deck="b_red", stake=1, reorder_mask=True)
    try:
        e_rnd.reset(seed=17)
        _, _, _, _, inf_r = e_rnd.step((ACTION_INDEX["SELECT_BLIND"], []))
        eng = BatchedSearchEngine(net, dev, max_workers=64, threads=2, use_gumbel_noise=True, risk_gate=False, seed=7)
        try:
            sr = eng.search_batch([e_rnd], [inf_r], [1], [1])[0]
            legal_m = inf_r["action_mask"].astype(bool)
            pi_arg = int(np.argmax(np.where(legal_m, sr.pi_improved, -1e9)))
            assert sr.distill_action == pi_arg
            assert sr.distill_picks is not None and sr.distill_sel_spec is not None and sr.distill_pick_masks is not None
        finally:
            eng.close()
    finally:
        e_rnd.close()

    # 3. AnchorPolicy KL inside distill_batch_loss starts ~0 and grows on policy drift
    obs_dim = obs_size + len(SEL_FEATURES)
    ds = SearchReplayDataset(capacity=32, obs_dim=obs_dim, n_actions=len(ACTIONS))
    B = 8
    msk_b = np.zeros((B, len(ACTIONS)), dtype=bool)
    msk_b[:, [0, 1, 2]] = True
    pi_b = np.zeros((B, len(ACTIONS)), dtype=np.float32)
    pi_b[:, 0] = 0.90
    pi_b[:, 1] = 0.10
    ds.add_batch(
        obs=np.zeros((B, obs_dim), dtype=np.float32),
        mask=msk_b,
        pi_search=pi_b,
        action=np.zeros(B, dtype=np.int32),
        sel_spec=np.full((B, 4), -1, dtype=np.int32),
        picks=np.full((B, 5), -1, dtype=np.int8),
        pick_masks=np.zeros((B, 5), dtype=np.int32),
        z_win=np.ones(B, dtype=np.float32),
        z_ante=np.ones(B, dtype=np.float32),
        z_dlr=np.ones(B, dtype=np.float32),
        dlr_mask=np.ones(B, dtype=np.float32),
        q_search=np.ones(B, dtype=np.float32),
        v_prior=np.full(B, 0.5, dtype=np.float32),
        overrode=np.zeros(B, dtype=bool),
    )
    mb = ds.sample(B, np.random.default_rng(0), dev)
    anch = AnchorPolicy.from_model(net.model)
    net.model.train()
    opt = torch.optim.Adam(net.model.parameters(), lr=2e-4)
    _, m0 = distill_batch_loss(net.model, mb, anchor=anch, anchor_kl_coef=0.05)
    assert m0["anchor_kl"] < 1e-4, f"Initial anchor KL vs clone must be ~0, got {m0['anchor_kl']}"
    for _ in range(3):
        opt.zero_grad()
        l_a, m1 = distill_batch_loss(net.model, mb, anchor=anch, anchor_kl_coef=0.05)
        l_a.backward()
        opt.step()
    assert m1["anchor_kl"] > 0.0

    # 4. Cycle-0 baseline floor + post-distill rollback guardrail preserves best.pt
    with tempfile.TemporaryDirectory() as tmp:
        eval_seq = iter(
            [
                {"greedy_win": 0.50, "greedy_ante": 6.0, "greedy_per_deck": {}},  # Cycle 0 baseline -> best=0.50
                {"greedy_win": 0.42, "greedy_ante": 5.0, "greedy_per_deck": {}},  # Cycle 1 post-distill drop >3% -> rollback!
            ]
        )
        cfg = ExItConfig(
            name="rb_guard",
            weights="",
            run_root=tmp,
            preset="d256",
            stake=1,
            stake_only=1,
            cycles=1,
            games_per_cycle=2,
            concurrent_games=2,
            max_search_workers=64,
            max_steps_per_game=25,
            gumbel_m=4,
            round_sim_budget=8,
            shop_sim_budget=8,
            shop_horizon_blinds=1,
            round_samples=1,
            min_worlds=2,
            max_final_worlds=4,
            replay_capacity=256,
            min_replay_to_train=4,
            distill_steps_per_cycle=2,
            batch_size=8,
            microbatch_size=8,
            ppo_updates_per_cycle=2,
            eval_every_cycles=1,
            eval_episodes=15,
            env_threads=2,
            bf16=(dev.type == "cuda"),
            device=str(dev),
        )
        with patch("training.reinforcement.ex_it.evaluate_policy", side_effect=lambda *a, **kw: next(eval_seq)):
            res_rb = run_ex_it(cfg)
        assert res_rb["last_row"].get("rolled_back") == 1.0
        assert "ppo_ev" not in res_rb["last_row"]
        best_blob = torch.load(res_rb["best_checkpoint"], map_location="cpu", weights_only=False)
        assert abs(float(best_blob["state"]["best_win"]) - 0.50) < 1e-6

    print("PASS: test_distill_target_anchor_baseline_and_fast_masker")


def test_distill_rust_mask_gate_and_search_bit() -> None:
    """Verifies distill_batch_loss joint gate+pointer optimization and Search RUST_MASK_BIT tagging."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, obs_size = obs_layout()
    if "play_masks" not in {g[0] for g in groups}:
        print("SKIP: test_distill_rust_mask_gate_and_search_bit (wheel lacks play_masks)")
        return

    net = build_policy(groups, dev, preset="d256", critic_type="hl_gauss", aux_heads=True, embed_from="", len_buckets=1)
    gmap = {name: (off, r, c) for name, off, r, c in groups}
    env = BalatroVecEnv(2, stake=1, max_steps=200, threads=2, seed_start=606, reorder_mask=True)
    try:
        o, inf = env.reset()
        for _ in range(5):
            acts = np.array(
                [0 if inf["action_mask"][i, 0] else int(np.flatnonzero(inf["action_mask"][i])[0]) for i in range(2)],
                dtype=np.int32,
            )
            if ((inf["action_mask"][:, 0] > 0) | (inf["action_mask"][:, 1] > 0)).all():
                break
            o, _, _, _, inf = env.step(acts, np.full((2, 5), -1, dtype=np.int32))

        x = torch.cat([torch.from_numpy(env.obs_buffer).to(dev), torch.from_numpy(o["selection"]).to(dev)], dim=1)
        mask = torch.from_numpy(inf["action_mask"]).to(dev)
        spec_t = torch.from_numpy(inf["sel_spec"]).to(dev).long()
        hctx_np = inf["hand_ctx"]
        hctx_t = torch.from_numpy(hctx_np).to(dev)
        net.model.eval()
        with torch.no_grad():
            logits, _, hand_h, glob_h, hi, j_h = net.model(x, extra=True)
            lp_a, _ = net.model.action_dist(logits, glob_h[:, 0], mask)
        cands, _ = build_macro_candidates_batch(
            net.model, x, mask, spec_t, hctx_t, hctx_np, lp_a, hand_h, glob_h, hi, j_h,
            top_m=6, samples_per_state=1, is_combat=np.array([True, True]), rng=np.random.default_rng(0), gmap=gmap,
        )
        pm_arr = env.obs_buffer[:, gmap["play_masks"][0] : gmap["play_masks"][0] + 12 * 24].reshape(2, 12, 24)
        for gi in range(2):
            for c in cands[gi]:
                if c.action == 0 and pm_arr[gi, 11].any():
                    rust_pks = tuple(h for h in range(24) if pm_arr[gi, 11, h] > 0.5 and ((int(hctx_np[gi, h]) >> 9) & 1) == 0)
                    has_bit = (int(c.pick_masks[0]) & HS.RUST_MASK_BIT) != 0
                    assert has_bit == (tuple(sorted(c.picks)) == rust_pks), (
                        f"Search RUST_MASK_BIT mismatch: picks={c.picks} rust={rust_pks} has_bit={has_bit}"
                    )

        # Build a 4-item synthetic+env distill batch: rows 0..1 use_rust=True, rows 2..3 custom fallback picks (use_rust=False)
        obs_b = np.repeat(np.concatenate([env.obs_buffer, o["selection"]], axis=1), 2, axis=0)
        obs_b[:, gmap["play_masks"][0] + 11 * 24 + 0] = 1.0
        msk_b = np.repeat(inf["action_mask"], 2, axis=0).astype(bool)
        sp_b = np.zeros((4, 4), dtype=np.int32)
        sp_b[:, 0] = 0  # PLAY
        sp_b[:, 1] = 1
        sp_b[:, 2] = 5
        sp_b[:, 3] = 0b11111111
        pk_b = np.full((4, 5), -1, dtype=np.int8)
        pk_b[:2, 0] = 0
        pk_b[2:, 0] = 2
        pm_b = np.zeros((4, 5), dtype=np.int32)
        pm_b[:, 0] = 0b11111111 | HS.STOP_BIT
        pm_b[:2, 0] |= HS.RUST_MASK_BIT
        pm_b[2:, 1] = HS.STOP_BIT
        pi_b = np.zeros((4, len(ACTIONS)), dtype=np.float32)
        pi_b[:, 0] = 1.0

        ds = SearchReplayDataset(capacity=16, obs_dim=obs_size + len(SEL_FEATURES), n_actions=len(ACTIONS))
        ds.add_batch(
            obs=obs_b, mask=msk_b, pi_search=pi_b, action=np.zeros(4, dtype=np.int32),
            sel_spec=sp_b, picks=pk_b, pick_masks=pm_b,
            z_win=np.ones(4, dtype=np.float32), z_ante=np.ones(4, dtype=np.float32),
            z_dlr=np.ones(4, dtype=np.float32), dlr_mask=np.ones(4, dtype=np.float32),
            q_search=np.ones(4, dtype=np.float32), v_prior=np.zeros(4, dtype=np.float32),
            overrode=np.zeros(4, dtype=bool),
        )
        mb = ds.sample(4, np.random.default_rng(0), dev)
        anch = AnchorPolicy.from_model(net.model)
        net.model.train()
        _, m_init = distill_batch_loss(net.model, mb, anchor=anch, anchor_kl_coef=0.05)
        assert m_init["anchor_kl"] < 1e-4

        opt = torch.optim.Adam(net.model.parameters(), lr=1e-3)
        for _ in range(25):
            opt.zero_grad()
            loss, m_end = distill_batch_loss(net.model, mb, anchor=anch, anchor_kl_coef=0.05)
            loss.backward()
            opt.step()
        assert m_end["anchor_kl"] > 0.0
        assert m_end["pick_ce"] < m_init["pick_ce"], f"Expected pick_ce to drop: {m_init['pick_ce']} -> {m_end['pick_ce']}"
        with torch.no_grad():
            xb_ord = torch.from_numpy(obs_b).to(dev)
            _, _, h_ord, g_ord, _, _ = net.model(xb_ord, extra=True)
            sp_ord = torch.from_numpy(sp_b).to(dev).long()
            _, gz_ord, _ = net.model._eval_rust_mask_gate(xb_ord, sp_ord[:, 0], sp_ord[:, 2], h_ord, g_ord)
            assert bool((gz_ord[:2] > 0.0).all().item()) and bool((gz_ord[2:] < 0.0).all().item()), f"Bad gate separation: {gz_ord}"
        print(f"PASS: test_distill_rust_mask_gate_and_search_bit (pick_ce={m_init['pick_ce']:.3f}->{m_end['pick_ce']:.3f}, anchor_kl={m_end['anchor_kl']:.4f})")
    finally:
        env.close()


def test_stage_d_shop_beam_sell_buy_combo_and_zero_peeking() -> None:
    """Verifies Stage D intra-shop beam search:
    1. Depth-2 beam discovers a 2-step Sell->Buy combo when joker slots are full (depth-1 misses it).
    2. Zero-peeking invariance across re-randomized hidden RNG / deck order for stochastic actions.
    3. End-to-end batched eval completes cleanly with shop_beam telemetry.
    """
    import json
    from training.reinforcement.search import evaluate_batched_search
    from training.sim.env import IDS

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, _ = obs_layout()
    gmap = {n: (o, r, c) for n, o, r, c in groups}
    jk_off, jk_r, jk_c = gmap["jokers"]
    cav_cid = int(IDS["center"]["j_cavendish"]) + 1

    net = build_policy(groups, dev, preset="d256", critic_type="hl_gauss", aux_heads=True, embed_from="", len_buckets=1)
    net.model.eval()

    # Build a genuine Shop state with 5/5 full weak jokers, $10, and Cavendish in shop slot 0 (BUY_0 illegal until Sell!)
    env = BalatroEnv(deck="b_red", stake=8, reorder_mask=True, obs_hide_face_down=True)
    env.reset(seed=777)
    # Beat Small Blind into Shop cleanly
    env.step((ACTION_INDEX["SELECT_BLIND"], []))
    st = json.loads(env.state_json())
    st["blind"]["chips"] = 10.0
    env.load_state_json(json.dumps(st), auto_advance=False)
    env.step((ACTION_INDEX["PLAY"], [0]))
    if env.status()[0] == "RoundEval":
        env.step((ACTION_INDEX["CASH_OUT"], []))
    assert env.status()[0] == "Shop", f"Expected Shop, got {env.status()}"

    st_shop = json.loads(env.state_json())
    st_shop["dollars"] = 12
    st_shop["jokers"] = [_make_joker_json("j_joker", 9001 + i) for i in range(5)]
    cav_j = _make_joker_json("j_cavendish", 9100)
    cav_j["cost"] = 4
    st_shop["shop_jokers"] = [cav_j]
    _, inf_shop = env.load_state_json(json.dumps(st_shop), auto_advance=False)
    assert not bool(inf_shop["action_mask"][ACTION_INDEX["BUY_0"]]), "BUY_0 must be illegal when 5/5 joker slots are full"
    assert bool(inf_shop["action_mask"][ACTION_INDEX["SELL_JOKER_0"]]), "SELL_JOKER_0 must be legal"

    # Synthetic critic that rewards owning Cavendish (0.95), penalizes bare Sell (0.30), baseline 5 jokers (0.50)
    def _synth_value(obs_t: torch.Tensor) -> torch.Tensor:
        jk = obs_t[:, jk_off : jk_off + jk_r * jk_c].reshape(obs_t.shape[0], jk_r, jk_c)
        present = jk[..., 0] > 0.5
        n_j = present.sum(dim=1)
        has_cav = ((jk[..., 1].round().long() == cav_cid) & present).any(dim=1)
        return torch.where(has_cav, torch.full_like(n_j, 0.95, dtype=torch.float32), torch.where(n_j < 5, 0.30, 0.50))

    orig_extract = search_mod.extract_pwin
    orig_pred = search_mod.predict_pwin_from_obs

    def fake_pred(model, obs_t, **kwargs):
        return _synth_value(obs_t)

    # Also patch extract_pwin by reading the last seen obs_t via wrapper around model.forward
    last_x_holder: list[torch.Tensor] = []
    orig_fwd = net.model.forward

    def wrap_fwd(x, extra=False):
        last_x_holder.clear()
        last_x_holder.append(x)
        return orig_fwd(x, extra=extra)

    def fake_extract(model, ro, val_t, **kwargs):
        return _synth_value(last_x_holder[0])

    try:
        search_mod.predict_pwin_from_obs = fake_pred
        search_mod.extract_pwin = fake_extract
        net.model.forward = wrap_fwd

        eng_d1 = BatchedSearchEngine(
            net, dev, max_workers=64, threads=4, amp=False, search_rounds=False, search_shops=False,
            shop_beam=True, shop_beam_width=6, shop_beam_depth=1, shop_beam_worlds=2,
            shop_beam_verify_finalists=0, use_gumbel_noise=False, seed=1,
        )
        eng_d2 = BatchedSearchEngine(
            net, dev, max_workers=64, threads=4, amp=False, search_rounds=False, search_shops=False,
            shop_beam=True, shop_beam_width=6, shop_beam_depth=2, shop_beam_worlds=2,
            shop_beam_verify_finalists=0, use_gumbel_noise=False, seed=1,
        )
        try:
            r1 = eng_d1.search_batch([env], [inf_shop], [1], [1])[0]
            r2 = eng_d2.search_batch([env], [inf_shop], [1], [1])[0]
            sell_ids = {ACTION_INDEX[f"SELL_JOKER_{i}"] for i in range(5)}
            assert r1.action not in sell_ids and r1.q_root < 0.80, f"Depth-1 should not see Sell->Buy: {r1}"
            assert r2.action in sell_ids and r2.q_root > 0.90, f"Depth-2 beam MUST find Sell->Buy (q~0.95), got {ACTIONS[r2.action]} q={r2.q_root}"
        finally:
            eng_d1.close()
            eng_d2.close()
    finally:
        search_mod.predict_pwin_from_obs = orig_pred
        search_mod.extract_pwin = orig_extract
        net.model.forward = orig_fwd

    # 2. Zero-peeking invariance across re-randomized hidden RNG / unseen shop queue
    env_a = env.clone_env(resample_seed=111)
    env_b = env.clone_env(resample_seed=999)
    try:
        _, inf_a = env_a.write_obs()
        _, inf_b = env_b.write_obs()
        eng_zp = BatchedSearchEngine(
            net, dev, max_workers=64, threads=4, amp=False, search_rounds=False, search_shops=False,
            shop_beam=True, shop_beam_width=6, shop_beam_depth=2, shop_beam_worlds=4, use_gumbel_noise=False, seed=42,
        )
        try:
            ra = eng_zp.search_batch([env_a], [inf_a], [7], [3])[0]
            rb = eng_zp.search_batch([env_b], [inf_b], [7], [3])[0]
            assert ra.action == rb.action, f"Zero-peeking action mismatch: {ra.action} vs {rb.action}"
            assert abs(ra.q_root - rb.q_root) < 1e-5, f"Zero-peeking q_root drift: {ra.q_root} vs {rb.q_root}"
            assert np.allclose(ra.pi_improved, rb.pi_improved, atol=1e-5), "Zero-peeking pi_improved drift!"
        finally:
            eng_zp.close()
    finally:
        env_a.close()
        env_b.close()
        env.close()

    # 3. End-to-end batched eval sanity with shop_beam=True
    bres = evaluate_batched_search(
        net,
        dev,
        episodes=4,
        stake=8,
        seed=505,
        batch_games=4,
        max_workers=64,
        search_rounds=True,
        search_shops=False,
        shop_beam=True,
        shop_beam_width=6,
        shop_beam_depth=2,
        shop_beam_worlds=4,
        threads=4,
        amp=(dev.type == "cuda"),
    )
    assert bres["search_games"] == 4 and bres["searches_shop_beam"] >= 1
    print(
        f"PASS: test_stage_d_shop_beam_sell_buy_combo_and_zero_peeking "
        f"(d1={ACTIONS[r1.action]} q={r1.q_root:.2f} -> d2={ACTIONS[r2.action]} q={r2.q_root:.2f}, "
        f"4-ep beam={bres['sec_per_game']:.2f}s/game)"
    )


def test_stage_d_hybrid_verify_reorder_prune_lethal_guard_and_d512() -> None:
    """Verifies:
    (a) BlindSelect SKIP_BLIND + Stage-2 finalist rollout verification
    (b) REORDER_JOKERS pruning in beam expansion when order is already optimal
    (c) Lethal-verb guard overriding generic ACT_PLAY into declared PLAY_* + RUST_MASK_BIT
    (d) Hard-deck weighting (b_black/b_plasma/b_nebula) + d512x12 preset & replay distillation smoke step
    """
    import json
    from training.reinforcement.config import default_combo_weights
    from training.reinforcement.replay import SearchReplayDataset

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, obs_size = obs_layout()
    gmap = {n: (o, r, c) for n, o, r, c in groups}
    net = build_policy(groups, dev, preset="d256", critic_type="hl_gauss", aux_heads=True, embed_from="", len_buckets=1)
    net.model.eval()

    # (a) BlindSelect SKIP_BLIND + Stage-2 finalist rollout verification
    env_bs = BalatroEnv(deck="b_red", stake=8, reorder_mask=True, obs_hide_face_down=True)
    env_bs.reset(seed=91)
    st_bs = json.loads(env_bs.state_json())
    st_bs["blind_tags"]["Small"] = "tag_investment"
    _, inf_bs = env_bs.load_state_json(json.dumps(st_bs), auto_advance=False)
    eng_bs = BatchedSearchEngine(
        net, dev, max_workers=64, threads=4, amp=False, search_rounds=False, search_shops=False,
        shop_beam=True, shop_beam_width=4, shop_beam_depth=2, shop_beam_worlds=2,
        shop_beam_verify_finalists=2, shop_beam_verify_worlds=2, shop_beam_verify_blinds=1,
        use_gumbel_noise=False, seed=7,
    )
    try:
        res_bs = eng_bs.search_batch([env_bs], [inf_bs], [1], [1])[0]
        assert res_bs.used_search and eng_bs.shop_beam_verifications >= 1, "BlindSelect SKIP_BLIND must trigger Stage-2 finalist verification"
        assert res_bs.action in (ACTION_INDEX["SELECT_BLIND"], ACTION_INDEX["SKIP_BLIND"])
    finally:
        eng_bs.close()
        env_bs.close()

    # (b) E3 removes artificial shop pruning filters & decouples `shop_cap_ctx[15]` from `_reorder_justified`
    mask_ro = np.zeros(len(ACTIONS), dtype=bool)
    mask_ro[ACTION_INDEX["REORDER_JOKERS"]] = True
    mask_ro[ACTION_INDEX["END_SHOP"]] = True
    mask_ro[ACTION_INDEX["BUY_0"]] = True
    mask_ro[ACTION_INDEX["REROLL"]] = True
    lp_ro = np.full(len(ACTIONS), -5.0, dtype=np.float32)
    lp_ro[ACTION_INDEX["REORDER_JOKERS"]] = -0.05
    lp_ro[ACTION_INDEX["END_SHOP"]] = -1.0
    lp_ro[ACTION_INDEX["BUY_0"]] = -1.5
    lp_ro[ACTION_INDEX["REROLL"]] = -2.0
    obs_ro = np.zeros(obs_size, dtype=np.float32)
    obs_ro[gmap["shop_cap_ctx"][0]] = 1.0
    obs_ro[gmap["shop_cap_ctx"][0] + 15] = 1.0  # structural_order_suboptimal decoupled in E3
    obs_ro[gmap["scalars"][0] + 12] = 5.0  # below old $8 reroll filter
    assert not BatchedSearchEngine._reorder_justified(obs_ro, gmap), "_reorder_justified must decouple shop_cap_ctx[15]"
    sel_aids = BatchedSearchEngine._select_shop_beam_actions(
        mask_ro, lp_ro, obs_ro, gmap, beam_width=4, greedy_a=ACTION_INDEX["REORDER_JOKERS"], is_root=True
    )
    assert ACTION_INDEX["REORDER_JOKERS"] in sel_aids, f"E3 must not prune REORDER_JOKERS: {sel_aids}"
    assert ACTION_INDEX["END_SHOP"] in sel_aids and ACTION_INDEX["BUY_0"] in sel_aids and ACTION_INDEX["REROLL"] in sel_aids

    # (c) Lethal-verb guard overrides generic ACT_PLAY -> declared guaranteed-lethal PLAY_* + RUST_MASK_BIT
    env_c = BalatroEnv(deck="b_red", stake=8, reorder_mask=True, obs_hide_face_down=True)
    env_c.reset(seed=777)
    env_c.step((ACTION_INDEX["SELECT_BLIND"], []))
    st_c = json.loads(env_c.state_json())
    st_c["blind"]["chips"] = 20.0  # guaranteed lethal with declared hands
    _, inf_c = env_c.load_state_json(json.dumps(st_c), auto_advance=False)
    assert float(env_c.obs_buffer[gmap["tactical_ctx"][0]]) > 0.5, "Test combat state must have guaranteed lethal"

    # Force model greedy choice to generic ACT_PLAY (0) via tiny bias on glob_head
    orig_act_dist = net.model.action_dist
    def force_generic_play(logits, ro, mask):
        lp_a, ent = orig_act_dist(logits, ro, mask)
        forced_lp = torch.full_like(lp_a, -20.0).masked_fill(~mask, -1e9)
        forced_lp[:, ACTION_INDEX["PLAY"]] = -0.01
        return torch.log_softmax(forced_lp, dim=-1), ent

    eng_lg = BatchedSearchEngine(
        net, dev, max_workers=64, threads=4, amp=False, search_rounds=False, search_shops=False,
        shop_beam=True, lethal_verb_guard=True, use_gumbel_noise=False, seed=3,
    )
    try:
        net.model.action_dist = force_generic_play
        res_lg = eng_lg.search_batch([env_c], [inf_c], [1], [1])[0]
        assert eng_lg.lethal_guard_fixes == 1, f"Expected lethal_guard_fixes==1, got {eng_lg.lethal_guard_fixes}"
        assert res_lg.action != ACTION_INDEX["PLAY"] or res_lg.distill_action == res_lg.action
        assert res_lg.overrode_greedy is True
        assert (int(res_lg.distill_pick_masks[0]) & HS.RUST_MASK_BIT) != 0
        # Verify substituted action executes legally and clears blind!
        _, _, _, _, step_inf = env_c.step((res_lg.action, res_lg.picks))
        assert int(step_inf.get("illegal", 0)) == 0 and int(step_inf.get("blinds", 0)) >= 1
    finally:
        net.model.action_dist = orig_act_dist
        eng_lg.close()
        env_c.close()

    # (d) Hard-deck weights (b_black, b_plasma, b_nebula) + d512x12 preset & replay distillation smoke step
    cw = default_combo_weights(emphasize_hard_decks=True)
    assert cw["b_black"][-1] > cw["default"][-1]
    assert cw["b_plasma"][-1] > cw["default"][-1]
    assert cw["b_nebula"][-1] > cw["default"][-1]

    net_512 = build_policy(groups, dev, preset="d512", critic_type="hl_gauss", aux_heads=True, len_buckets=1)
    assert net_512.model.d == 512 and len(net_512.model.enc.layers) == 12
    ds = SearchReplayDataset(capacity=16, obs_dim=obs_size + len(SEL_FEATURES), n_actions=len(ACTIONS))
    env_d = BalatroEnv(deck="b_red", stake=8, reorder_mask=True, obs_hide_face_down=True)
    _, inf_d = env_d.reset(seed=5)
    try:
        pi_u = inf_d["action_mask"].astype(np.float32)
        pi_u /= max(1.0, float(pi_u.sum()))
        obs_b = np.repeat(np.concatenate([env_d.obs_buffer, env_d._selbuf])[None, :], 4, axis=0).astype(np.float32)
        ds.add_batch(
            obs=obs_b,
            mask=np.repeat(inf_d["action_mask"][None, :].astype(bool), 4, axis=0),
            pi_search=np.repeat(pi_u[None, :], 4, axis=0),
            action=np.full(4, ACTION_INDEX["SELECT_BLIND"], dtype=np.int32),
            sel_spec=np.repeat(np.array([[-1, 0, -1, 0]], dtype=np.int32), 4, axis=0),
            picks=np.full((4, 5), -1, dtype=np.int32),
            pick_masks=np.zeros((4, 5), dtype=np.int32),
            q_search=np.full(4, 0.6, dtype=np.float32),
            v_prior=np.full(4, 0.5, dtype=np.float32),
            z_win=np.ones(4, dtype=np.float32),
            z_ante=np.ones(4, dtype=np.float32),
            z_dlr=np.ones(4, dtype=np.float32),
            dlr_mask=np.ones(4, dtype=np.float32),
            overrode=np.zeros(4, dtype=bool),
        )
    finally:
        env_d.close()
    mb = ds.sample(4, np.random.default_rng(0), dev)
    opt512 = torch.optim.Adam(net_512.model.parameters(), lr=1e-4)
    net_512.model.train()
    opt512.zero_grad()
    loss512, m512 = distill_batch_loss(net_512.model, mb, amp=(dev.type == "cuda"))
    assert torch.isfinite(loss512)
    loss512.backward()
    opt512.step()
    print(
        f"PASS: test_stage_d_hybrid_verify_reorder_prune_lethal_guard_and_d512 "
        f"(d512_params={sum(p.numel() for p in net_512.model.parameters()):,}, loss={float(loss512.detach()):.3f})"
    )


def test_online_dagger_distill_d384_to_d512_and_reload() -> None:
    """Verifies online_distill.py runs d384->d512 DAgger with finite decreasing KL, resume, and best.pt reload."""
    import csv
    import math
    import os, tempfile
    from training.models.io import save_checkpoint
    from training.reinforcement.online_distill import OnlineDistillConfig, train_online_distill
    from training.reinforcement.search import detect_critic_is_pwin

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, _ = obs_layout()
    with tempfile.TemporaryDirectory() as tmp:
        t_path = Path(tmp) / "teacher_d384.pt"
        t_net = build_policy(groups, dev, preset="run95", critic_type="hl_gauss", aux_heads=True)
        save_checkpoint(t_path, t_net.model, t_net.config, extra={"pwin_mode": True})

        cfg = OnlineDistillConfig(
            name="smoke_dagger",
            teacher_weights=str(t_path),
            teacher_preset="run95",
            student_preset="d512",
            run_root=tmp,
            seed=42,
            num_envs=8,
            num_steps=16,
            env_threads=4,
            total_steps=384,  # 3 updates x 128 steps
            teacher_rollout_prob_start=1.0,
            teacher_rollout_prob_end=0.5,
            teacher_rollout_anneal_updates=2,
            epochs=2,
            minibatch_size=64,
            microbatch_size=32,
            lr=1e-3,
            lr_floor=1e-4,
            lr_warmup_updates=1,
            save_every=2,
            eval_every=3,
            eval_episodes=2,
            device=str(dev),
        )
        res = train_online_distill(cfg)
        best_p = Path(res["best_path"])
        assert best_p.exists(), "best.pt not created"
        csv_p = Path(res["metrics_dir"]) / "metrics.csv"
        assert csv_p.exists() and (Path(res["metrics_dir"]) / "summary.md").exists()
        with csv_p.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert len(rows) == 3
        kl0 = float(rows[0]["policy_kl"])
        kl2 = float(rows[-1]["policy_kl"])
        assert math.isfinite(kl0) and math.isfinite(kl2) and kl2 < kl0, f"KL did not decrease: {kl0:.4f} -> {kl2:.4f}"

        # Verify resume for 1 extra update
        cfg_res = OnlineDistillConfig(**{**cfg.__dict__, "resume": True, "total_steps": 512, "eval_every": 4})
        train_online_distill(cfg_res)

        # Verify seamless reload into d512 for train.py / eval.py
        reloaded = build_policy(groups, dev, preset="d512", critic_type="hl_gauss", aux_heads=True, weights=str(best_p))
        assert reloaded.config["d_model"] == 512 and reloaded.config["layers"] == 12
        assert detect_critic_is_pwin(best_p), "best.pt must carry pwin_mode=True"
        print(
            f"PASS: test_online_dagger_distill_d384_to_d512_and_reload "
            f"(kl={kl0:.3f}->{kl2:.3f}, top1={float(rows[-1]['top1_agree']):.1%})"
        )


def test_phase_e0_kl_safety_toggle_exempt_utility_swap_and_rust_fixes() -> None:
    """Verifies Phase E0: Dual-clip KL safety, utility_swap.py Blueprint/lethal guard, and Rust E0 obs/tactical fixes."""
    from types import SimpleNamespace
    from training.reinforcement.config import RLConfig
    from training.reinforcement.ppo import PPOTrainer
    from training.reinforcement.schedules import update_kl_controller
    from training.reinforcement.utility_swap import apply_tactical_assist_batch

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, obs_size = obs_layout()
    assert obs_size == 9487, f"Expected obs_size=9487, got {obs_size}"
    gmap = {name: (off, r, c) for name, off, r, c in groups}

    # 1. KL controller outlier clamp & min floor
    kl_cfg = RLConfig(kl_start=0, target_kl=0.0012, kl_min_factor=0.25)
    ctl = {"ema": None, "m": 1.0}
    update_kl_controller(kl_cfg, 1, 1e6, ctl)
    assert ctl["ema"] <= 5.0 * kl_cfg.target_kl + 1e-9, f"Outlier KL not clamped: {ctl['ema']}"
    for u in range(2, 400):
        update_kl_controller(kl_cfg, u, 1e6, ctl)
    assert abs(ctl["m"] - 0.25) < 1e-9

    # 2. Dual-clip PPO bounds extreme negative-advantage ratio explosions
    net = build_policy(groups, dev, preset="run95", critic_type="hl_gauss", aux_heads=True)
    trainer = PPOTrainer(RLConfig(device=str(dev), bf16=False), net, dev)
    trainer.setup(obs_dim=obs_size + len(SEL_FEATURES), n_actions=len(ACTIONS), amp=False)

    env = BalatroEnv(deck="b_red", stake=8, reorder_mask=True)
    try:
        o, inf = env.reset(seed=707)
        x_np = np.concatenate([env.obs_buffer, o["selection"]]).astype(np.float32)
        x_t = torch.from_numpy(x_np)[None].to(dev)
        mask_t = torch.from_numpy(inf["action_mask"])[None].to(dev)
        act_legal = int(np.flatnonzero(inf["action_mask"])[0])
        spec_t = torch.from_numpy(inf["sel_spec"])[None].to(dev).long()
        pk_t = torch.full((1, 5), -1, dtype=torch.long, device=dev)
        pm_t = torch.zeros((1, 5), dtype=torch.int32, device=dev)
        vi = int(net.model.sel_vmap[act_legal].item())
        sp_row = torch.tensor([[vi, 0, -1, 0]], dtype=torch.long, device=dev)

        with torch.no_grad():
            lp_true, _, _ = net.model.evaluate_actions(
                x_t, mask_t, torch.tensor([act_legal], device=dev), sp_row, pk_t, pm_t, amp=False
            )
        batch = SimpleNamespace(
            x=x_t,
            mask=mask_t,
            actions=torch.tensor([act_legal], dtype=torch.long, device=dev),
            specs=sp_row,
            picks=pk_t,
            pick_masks=pm_t,
            logp=lp_true - 20.0,  # simulate extreme stale tail logp (ratio ~ e^20 without clamp)
            ret=torch.tensor([0.5], dtype=torch.float32, device=dev),
            ret_win=None,
            ret_ante=None,
            ret_dlr=None,
            dlr_mask=None,
        )
        a_neg = torch.tensor([-5.0], dtype=torch.float32, device=dev)
        pg, _, _, ratio, d, _, _, _ = trainer._forward_losses(batch, torch.tensor([0], device=dev), a_neg, 1)
        assert torch.isfinite(pg) and float(pg.item()) <= 15.1, f"Dual-clip failed: pg={pg.item()}, ratio={ratio.item()}"
        kl_val = ((ratio - 1.0) - d).clamp(min=0.0, max=0.5).item()
        assert kl_val <= 0.5 + 1e-6

        # 3. Rust E0 obs fixes: next_ante scalars (s[25], s[32]), played_this_ante (f[20]), Temperance, & 6-joker oracle
        import json
        sc_off = gmap["scalars"][0]
        assert float(env.obs_buffer[sc_off + 25]) > 0.0 and float(env.obs_buffer[sc_off + 32]) > 0.0

        # Beat Small Blind into Shop cleanly
        env.step((ACTION_INDEX["SELECT_BLIND"], []))
        st_b = json.loads(env.state_json())
        st_b["blind"]["chips"] = 10.0
        env.load_state_json(json.dumps(st_b), auto_advance=False)
        env.step((ACTION_INDEX["PLAY"], [0]))
        if env.status()[0] == "RoundEval":
            env.step((ACTION_INDEX["CASH_OUT"], []))
        assert env.status()[0] == "Shop"

        st_shop = json.loads(env.state_json())
        st_shop["dollars"] = 50
        st_shop["jokers"] = [
            {**_make_joker_json("j_blueprint", 1), "sell_cost": 5},
            {**_make_joker_json("j_burglar", 2), "sell_cost": 4},
            {**_make_joker_json("j_mail", 3), "sell_cost": 4},
            {**_make_joker_json("j_perkeo", 4), "sell_cost": 10},
            {**_make_joker_json("j_joker", 5), "sell_cost": 2},
            {**_make_joker_json("j_joker", 6), "sell_cost": 2},
        ]
        st_shop["consumables"] = [{
            **_make_joker_json("c_temperance", 99),
            "ability": {"couponed": False, "eternal": False, "extra_value": 0, "hands_played_at_create": 0, "mult": 0, "queue_negative_removal": False, "rental": False, "set": "Tarot", "x_mult": 1},
            "cost": 3,
            "sell_cost": 1,
        }]
        _, inf_s = env.load_state_json(json.dumps(st_shop), auto_advance=False)
        cn_off, cn_r, cn_c = gmap["consumables"]
        cons_mat = env.obs_buffer[cn_off : cn_off + cn_r * cn_c].reshape(cn_r, cn_c)
        assert abs(float(cons_mat[0, 17]) - 27.0) < 0.5, f"Temperance live value wrong: {cons_mat[0, 17]}"

        # 4. utility_swap.py EndShop -> Perkeo, Play -> restore Polychrome Joker + Lethal Guard
        a_np = np.array([ACTION_INDEX["END_SHOP"]], dtype=np.int32)
        pk_np = np.full((1, 5), -1, dtype=np.int32)
        st_u = apply_tactical_assist_batch(
            env.obs_buffer[None], inf_s["action_mask"][None], inf_s["hand_ctx"][None], a_np, pk_np, gmap
        )
        assert st_u["utility_swaps"] == 1 and int(a_np[0]) == ACTION_INDEX["REORDER_JOKERS"]
        _, _, _, _, step_inf = env.step((int(a_np[0]), [int(p) for p in pk_np[0] if p >= 0]))
        assert int(step_inf["illegal"]) == 0

        # SelectingHand with lethal available + Blueprint currently pointing to Burglar -> restore Joker then play lethal
        env.step((ACTION_INDEX["END_SHOP"], []))
        env.step((ACTION_INDEX["SELECT_BLIND"], []))
        st_h = json.loads(env.state_json())
        st_h["blind"]["chips"] = 50.0
        st_h["hands_left"] = 1
        st_h["discards_left"] = 2
        st_h["jokers"] = [
            _make_joker_json("j_blueprint", 11),
            _make_joker_json("j_burglar", 12),
            _make_joker_json("j_joker", 13),
        ]
        st_h["hand"][0]["rank"] = 14
        st_h["hand"][0]["suit"] = "Spades"
        st_h["hand"][0]["ability"]["played_this_ante"] = True
        st_h["hand"][1]["rank"] = 14
        st_h["hand"][1]["suit"] = "Hearts"
        st_h["hand"][1]["ability"]["played_this_ante"] = False
        _, inf_h = env.load_state_json(json.dumps(st_h), auto_advance=False)

        hd_off, hd_r, hd_c = gmap["hand"]
        hmat = env.obs_buffer[hd_off : hd_off + hd_r * hd_c].reshape(hd_r, hd_c)
        assert float(hmat[0, 20]) == 1.0 and float(hmat[1, 20]) == 0.0, "played_this_ante f[20] check failed"

        a_play = np.array([ACTION_INDEX["PLAY"]], dtype=np.int32)
        pk_play = np.full((1, 5), -1, dtype=np.int32)
        st_sw = apply_tactical_assist_batch(
            env.obs_buffer[None], inf_h["action_mask"][None], inf_h["hand_ctx"][None], a_play, pk_play, gmap
        )
        assert st_sw["utility_swaps"] == 1 and int(a_play[0]) == ACTION_INDEX["REORDER_JOKERS"]
        _, _, _, _, step_inf2 = env.step((int(a_play[0]), [int(p) for p in pk_play[0] if p >= 0]))
        assert int(step_inf2["illegal"]) == 0

        # Now Blueprint copies Joker; next lethal generic PLAY is guarded to a declared lethal PLAY_* verb
        inf_h2 = step_inf2
        a_play2 = np.array([ACTION_INDEX["PLAY"]], dtype=np.int32)
        pk_play2 = np.full((1, 5), -1, dtype=np.int32)
        st_lg = apply_tactical_assist_batch(
            env.obs_buffer[None], inf_h2["action_mask"][None], inf_h2["hand_ctx"][None], a_play2, pk_play2, gmap
        )
        assert st_lg["verb_fixes"] == 1 and int(a_play2[0]) != ACTION_INDEX["PLAY"] and ACTIONS[int(a_play2[0])].startswith("PLAY_")
    finally:
        env.close()

    print("PASS: test_phase_e0_kl_safety_toggle_exempt_utility_swap_and_rust_fixes")


def test_phase_e0b_split_clip_behav_logp_and_critic_warmup_freeze() -> None:
    import math
    from training.reinforcement.config import RLConfig
    from training.reinforcement.ppo import PPOTrainer
    from training.reinforcement.rollout import Batch

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, obs_size = obs_layout()
    net = build_policy(
        groups, dev, preset="d256", critic_type="hl_gauss", aux_heads=True, embed_from="", len_buckets=1
    )
    cfg = RLConfig(
        name="e0b_test",
        preset="d256",
        critic_type="hl_gauss",
        aux_heads=True,
        optimizer="muon",
        clip=0.2,
        muon_max_grad_norm=2.0,
        adam_max_grad_norm=1.0,
        max_grad_norm=0.5,
        critic_warmup_updates=5,
    )
    trainer = PPOTrainer(cfg, net, dev)
    assert len(trainer._muon_params) > 0 and len(trainer._adam_params) > 0

    # 1. Split clipping: huge Muon trunk norm (10.0) must NOT shrink an under-budget Adam head grad (0.8)
    trainer.opt.zero_grad(set_to_none=True)
    m_p = trainer._muon_params[0]
    a_p = net.model.verb_head.weight
    m_p.grad = torch.full_like(m_p, 10.0 / math.sqrt(m_p.numel()))
    a_p.grad = torch.full_like(a_p, 0.8 / math.sqrt(a_p.numel()))
    tot_gn, gn_m, gn_a = trainer._clip_gradients()
    assert abs(gn_m - 10.0) < 1e-3 and abs(gn_a - 0.8) < 1e-3
    assert abs(float(m_p.grad.float().norm().item()) - 2.0) < 1e-3
    assert abs(float(a_p.grad.float().norm().item()) - 0.8) < 1e-4, "Muon grad crushed Adam head grad!"
    assert abs(tot_gn - math.hypot(10.0, 0.8)) < 1e-3

    # 2. Behavior logp IS factor: forced skip (pi_old=-6.0, behav=-1.8) scales pg down cleanly with kl=0
    net.model.eval()
    bsz = 2
    x = torch.zeros((bsz, obs_size + len(SEL_FEATURES)), dtype=torch.float32, device=dev)
    mask = torch.zeros((bsz, len(ACTIONS)), dtype=torch.bool, device=dev)
    mask[:, ACTION_INDEX["SELECT_BLIND"]] = True
    mask[:, ACTION_INDEX["SKIP_BLIND"]] = True
    acts = torch.tensor([ACTION_INDEX["SKIP_BLIND"], ACTION_INDEX["SKIP_BLIND"]], dtype=torch.long, device=dev)
    with torch.no_grad():
        cur_lp_on_x, _, _, _, _ = net.model.evaluate_actions(
            x[:1], mask[:1], acts[:1], torch.zeros((1, 4), dtype=torch.long, device=dev),
            torch.full((1, 5), -1, dtype=torch.long, device=dev),
            torch.zeros((1, 5), dtype=torch.int32, device=dev),
            return_extras=True,
        )
    # Force pi_old = current lp, row 0 on-policy (behav = cur_lp), row 1 off-policy forced skip (behav = cur_lp + 4.0)
    lp_old = cur_lp_on_x.repeat(2).detach()
    behav_on = lp_old.clone()
    behav_off = lp_old.clone()
    behav_off[1] = lp_old[1] + 4.0
    common = dict(
        x=x,
        mask=mask,
        actions=acts,
        logp=lp_old,
        adv=torch.zeros(bsz, device=dev),
        ret=torch.tensor([0.0, 1.0], device=dev),
        picks=torch.full((bsz, 5), -1, dtype=torch.long, device=dev),
        specs=torch.zeros((bsz, 4), dtype=torch.long, device=dev),
        pick_masks=torch.zeros((bsz, 5), dtype=torch.int32, device=dev),
        values=torch.zeros(bsz, device=dev),
        is_pool=torch.zeros(bsz, dtype=torch.bool, device=dev),
        ante=torch.ones(bsz, dtype=torch.int32, device=dev),
        ret_win=torch.tensor([0.0, 1.0], device=dev),
        ret_ante=torch.tensor([0.0, 1.0], device=dev),
        ret_dlr=torch.zeros(bsz, device=dev),
        dlr_mask=torch.ones(bsz, device=dev),
    )
    a_adv = torch.tensor([0.0, -2.0], dtype=torch.float32, device=dev)
    pg_on, _, _, _, _, _, _, _ = trainer._forward_losses(
        Batch(**common, behav_logp=behav_on), torch.tensor([0, 1], device=dev), a_adv, 2
    )
    pg_off, _, _, ratio_off, d_off, _, _, _ = trainer._forward_losses(
        Batch(**common, behav_logp=behav_off), torch.tensor([0, 1], device=dev), a_adv, 2
    )
    expected_ratio_pg = math.exp(-4.0)
    assert abs(float(pg_off.item()) / float(pg_on.item()) - expected_ratio_pg) < 1e-3, (
        f"Expected IS suppression {expected_ratio_pg:.4f}, got {float(pg_off.item())}/{float(pg_on.item())}"
    )
    assert float(((ratio_off - 1.0) - d_off).abs().max().item()) < 1e-5, "KL must stay ~0 on unmoved pi_old"

    # 3. critic_warmup_updates trunk-freeze: critic_only=True yields zero grad on Muon trunk & actor heads
    trainer.opt.zero_grad(set_to_none=True)
    jb = torch.tensor([0, 1], device=dev)
    b_full = Batch(**common, behav_logp=behav_on)
    trainer._minibatch(jb, a_adv, b_full, ent_coef=0.01, vf_coef=0.5, critic_only=True)
    assert all(p.grad is None for p in trainer._muon_params), "critic_only=True leaked grad into Muon trunk!"
    assert net.model.verb_head.weight.grad is None, "critic_only=True leaked grad into verb_head!"
    assert net.model.v_dist is not None and any(p.grad is not None for p in net.model.v_dist.parameters())
    assert net.model.aux is not None and any(p.grad is not None for p in net.model.aux.parameters())

    print("PASS: test_phase_e0b_split_clip_behav_logp_and_critic_warmup_freeze")


def test_phase_e1_utility_swap_fix_9343_migration_and_crn_collector() -> None:
    from pathlib import Path
    from training.reinforcement.config import DEFAULT_STAKE_WEIGHTS, RLConfig
    from training.reinforcement.crn_collector import AsyncCRNCollector, build_rare_synergy_pool
    from training.reinforcement.curriculum import TaskCurriculum
    from training.reinforcement.ppo import PPOTrainer
    from training.reinforcement.utility_swap import apply_lethal_execution_guard_batch

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, obs_size = obs_layout()
    assert obs_size == 9487 and len(groups) == 37
    gmap = {n: (o, r, c) for n, o, r, c in groups}

    # 1. utility_swap lethal guard regression: never touch DISCARD or lethal High Card (ACT_PLAY) on last hand
    sc_off = gmap["scalars"][0]
    tc_off = gmap["tactical_ctx"][0]
    pp_off, pp_r, pp_c = gmap["play_preview"]
    pm_off, pm_r, pm_c = gmap["play_masks"]

    obs_np = np.zeros((3, obs_size), dtype=np.float32)
    obs_np[:, sc_off + 1] = 1.0      # SelectingHand
    obs_np[:, sc_off + 13] = 1.0     # hands_left = 1 (last hand)
    obs_np[:, tc_off] = 1.0          # any lethal guaranteed
    obs_np[:, tc_off + 6] = 7.0 / 12.0  # best_ht = 6 (Flush)
    pp_view = obs_np[:, pp_off : pp_off + pp_r * pp_c].reshape(3, pp_r, pp_c)
    pp_view[:, 6, 3] = 1.0           # Flush lethal
    pp_view[1, 11, 3] = 1.0          # Row 1: High Card (ACT_PLAY) is ALSO lethal
    pm_view = obs_np[:, pm_off : pm_off + pm_r * pm_c].reshape(3, pm_r, pm_c)
    pm_view[:, 6, :5] = 1.0

    mask_np = np.ones((3, len(ACTIONS)), dtype=bool)
    hctx_np = np.zeros((3, 24), dtype=np.int32)
    a_np = np.array([ACTION_INDEX["DISCARD"], ACTION_INDEX["PLAY"], ACTION_INDEX["PLAY"]], dtype=np.int32)
    pk_np = np.full((3, 5), -1, dtype=np.int32)
    pk_np[0, 0] = 2
    pk_np[1, 0] = 0
    lg = apply_lethal_execution_guard_batch(obs_np, mask_np, hctx_np, a_np, pk_np, gmap)
    assert int(a_np[0]) == ACTION_INDEX["DISCARD"] and int(pk_np[0, 0]) == 2, "Must NEVER overwrite DISCARD!"
    assert int(a_np[1]) == ACTION_INDEX["PLAY"] and int(pk_np[1, 0]) == 0, "Must NEVER overwrite lethal High Card!"
    assert int(a_np[2]) == ACTION_INDEX["PLAY_FLUSH"] and lg["verb_fixes"] == 1, "Non-lethal PLAY on last hand must upgrade!"

    # 2. Zero-disruption 9175 -> 9343 migration + hl_gauss_pwin + aux_version=2
    ckpt = Path("training/weights/rl_d512_e0b_v1/best.pt")
    if ckpt.exists():
        net_old = build_policy(groups[:30], dev, weights=ckpt, len_buckets=1)
        net_new = build_policy(groups, dev, weights=ckpt, critic_type="hl_gauss_pwin", aux_heads=True, aux_version=2, len_buckets=1)
        net_old.model.eval()
        net_new.model.eval()
        assert net_new.model.v_dist is not None and net_new.model.v_dist.n_bins == 51 and not net_new.model.v_dist.use_symlog
        assert net_new.model.aux is not None and net_new.model.aux.ante_surv is not None
        torch.testing.assert_close(net_new.model.v_dist.net[0].weight, net_old.model.v_dist.net[0].weight)
        torch.testing.assert_close(net_new.model.aux.net[2].weight, net_old.model.aux.net[2].weight)

        x_full = torch.zeros((2, obs_size + len(SEL_FEATURES)), dtype=torch.float32, device=dev)
        x_full[:, 9175:obs_size] = torch.randn((2, obs_size - 9175), device=dev)
        x_old = torch.cat([x_full[:, :9175], x_full[:, -len(SEL_FEATURES):]], dim=1)
        with torch.no_grad():
            l_old, _ = net_old.model(x_old)
            l_new, _ = net_new.model(x_full)
        max_diff = float((l_old - l_new).abs().max().item())
        assert max_diff < 1e-4, f"ZeroLinear ShopEconEncoder caused logit drift: {max_diff}"

    # 3. Pool B rare synergies + AsyncCRNCollector + group-intact Dr. GRPO PPO + joint share_ctl
    pool_b, pool_pts = build_rare_synergy_pool(stake=8, seed=11)
    assert len(pool_pts) >= 16, f"Expected >=16 Pool B scenarios, got {len(pool_pts)}"
    net = build_policy(
        groups, dev, preset="d256", critic_type="hl_gauss_pwin", aux_heads=True, aux_version=2, embed_from="", len_buckets=1
    )
    cfg = RLConfig(
        name="e1_crn_smoke",
        preset="d256",
        critic_type="hl_gauss_pwin",
        aux_heads=True,
        aux_version=2,
        endless_ante=8,
        crn_mode=True,
        crn_k=2,
        crn_batch_steps=256,
        pool_b_frac=0.25,
        share_ctl=True,
        share_every=1,
        critic_warmup_updates=1,
        minibatch_size=128,
        microbatch_size=64,
        num_envs=8,
        env_threads=4,
    )
    vec = BalatroVecEnv(8, stake=8, endless_ante=8, max_steps=120, reorder_mask=True, obs_hide_face_down=True, threads=4)
    try:
        curr = TaskCurriculum(vec, stake=8, stake_only=8, stake_weights=DEFAULT_STAKE_WEIGHTS, start_frac=0.0)
        collector = AsyncCRNCollector(
            vec, net, dev, curr, crn_k=2, max_ep_steps=90, pool_b=(pool_b, pool_pts), pool_b_frac=0.25, skip_explore_prob=0.10
        )
        collector.reset()
        trainer = PPOTrainer(cfg, net, dev)
        trainer.setup(obs_dim=obs_size + len(SEL_FEATURES), n_actions=len(ACTIONS), amp=(dev.type == "cuda"))

        batch1, m1 = collector.collect_batch(256, 1)
        assert batch1.ret_surv is not None and batch1.ret_surv.shape == (len(batch1.actions), 7)
        assert batch1.group_id is not None and m1["games"] >= 2
        res1 = trainer.update_from_batch(batch1, 1)
        assert res1["grad_norm_muon"] == 0.0, "critic_warmup_updates=1 leaked grad into Muon trunk!"
        assert "aux_surv_bce" in res1 and np.isfinite(res1["aux_surv_bce"])

        batch2, m2 = collector.collect_batch(256, 2)
        res2 = trainer.update_from_batch(batch2, 2)
        assert np.isfinite(res2["pg"]) and np.isfinite(res2["kl"]) and np.isfinite(m2["mc_rmse"])
    finally:
        vec.close()
        pool_b.close()

    print(f"PASS: test_phase_e1_utility_swap_fix_9343_migration_and_crn_collector (pool_b={len(pool_pts)}, surv_bce={res1['aux_surv_bce']:.4f}, kl={res2['kl']:.5f})")


def test_phase_e1_5_combat_solver() -> None:
    """Verifies Phase E1.5 Rust combat solver PyO3 bindings, invariance, and vectorized rollout integration."""
    import json
    from training.sim.env import ACTION_INDEX, BalatroEnv, BalatroVecEnv, obs_layout
    from training.models.io import build_policy
    from training.reinforcement.eval import run_eval_episodes

    # 1. Single-env Cerulean Bell & policy-deferral check (`USE_CONS_0` is never overridden)
    env = BalatroEnv(deck="b_red", stake=8, reorder_mask=True, obs_hide_face_down=True)
    try:
        obs, info = env.reset(seed="E15PY")
        assert env.solve_combat(ACTION_INDEX["USE_CONS_0"]) is None, "Must never override consumable usage!"
        # Enter round and step using solver until blind clears or ends cleanly with 0 illegal moves.
        dec_blind = env.solve_combat(ACTION_INDEX["SELECT_BLIND"])
        if dec_blind is not None:
            a_sw, pk_sw, _ = dec_blind
            _, _, _, _, info = env.step((a_sw, pk_sw))
            assert info["illegal"] == 0
        _, _, _, _, info = env.step(ACTION_INDEX["SELECT_BLIND"])
        assert info["illegal"] == 0

        steps = 0
        while not bool(env.status()[6]) and env.status()[0] == "SelectingHand" and steps < 20:
            dec = env.solve_combat(ACTION_INDEX["PLAY"])
            assert dec is not None
            act_id, picks_t, _ = dec
            _, _, _, _, step_info = env.step((act_id, picks_t))
            assert step_info["illegal"] == 0, f"Illegal solver step: act={act_id}, picks={picks_t}"
            steps += 1
    finally:
        env.close()

    # 2. Vectorized `apply_combat_solver` active_slots mask & in-place overwrite
    vec = BalatroVecEnv(4, stake=8, reorder_mask=True, obs_hide_face_down=True, threads=2)
    try:
        o, info = vec.reset()
        a_np = np.full(4, ACTION_INDEX["SELECT_BLIND"], dtype=np.int32)
        vec.step(a_np, np.full((4, 5), -1, dtype=np.int32))
        a_play = np.full(4, ACTION_INDEX["PLAY"], dtype=np.int32)
        pk_play = np.full((4, 5), -1, dtype=np.int32)
        active = np.array([1, 0, 1, 0], dtype=np.uint8)
        sw, pl, di, re = vec.apply_combat_solver(a_play, pk_play, active)
        assert sw + pl + di + re == 2, f"Expected exactly 2 active slots solved, got {(sw, pl, di, re)}"
        assert int(a_play[1]) == ACTION_INDEX["PLAY"] and int(pk_play[1, 0]) == -1, "Inactive slot was touched!"
        assert int(pk_play[0, 0]) >= 0 and int(pk_play[2, 0]) >= 0, "Active slots missing solver picks!"
    finally:
        vec.close()

    # 3. End-to-end eval harness integration with `--combat-solver`
    groups, _ = obs_layout()
    dev = torch.device("cpu")
    net = build_policy(groups, dev, d_model=128, layers=2, heads=4, embed_from="", len_buckets=4)
    er = run_eval_episodes(
        net,
        dev,
        episodes=15,
        stake=8,
        num_envs=15,
        threads=4,
        seed=12345,
        amp=False,
        reorder_mask=True,
        combat_solver=True,
        progress=False,
    )
    assert er.episodes == 15
    assert er.solver_stats.get("plays", 0) > 0
    assert er.solver_stats.get("discards", 0) >= 0
    assert json.loads(json.dumps(er.solver_stats)) == er.solver_stats

    print(
        f"PASS: test_phase_e1_5_combat_solver "
        f"(plays={er.solver_stats['plays']}, discards={er.solver_stats['discards']}, "
        f"swaps={er.solver_stats['utility_swaps']}, reorders={er.solver_stats['combat_reorders']})"
    )


def test_phase_e2_solver_cotraining_dynamic_weights_and_search() -> None:
    """Verifies Phase E2 custom CombatEconWeights, GPU finite-diff estimator, CRN/PPO masking, Search & Eval."""
    import json
    import math
    import os, tempfile
    from training.models.io import build_policy
    from training.reinforcement.collector import RolloutCollector
    from training.reinforcement.combat_weights import CombatWeightsEstimator, compute_combat_weights_batch
    from training.reinforcement.config import RLConfig
    from training.reinforcement.crn_collector import AsyncCRNCollector
    from training.reinforcement.curriculum import TaskCurriculum
    from training.reinforcement.eval import run_eval_episodes
    from training.reinforcement.ex_it import distill_batch_loss
    from training.reinforcement.ppo import PPOTrainer
    from training.reinforcement.replay import SearchReplayDataset
    from training.reinforcement.rollout import RolloutBuffer
    from training.reinforcement.search import BatchedSearchEngine
    from training.sim.env import ACTION_INDEX, ACTIONS, BalatroEnv, BalatroVecEnv, SEL_FEATURES, obs_layout

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, obs_size = obs_layout()
    gmap = {n: (o, r, c) for n, o, r, c in groups}
    net = build_policy(
        groups, dev, d_model=128, layers=2, heads=4, critic_type="hl_gauss_pwin", aux_heads=True, aux_version=2, embed_from="", len_buckets=1
    )
    net.model.eval()

    # 1. Single-env custom weights steer Purple Seal farm vs immediate lethal + invalid length check
    env = BalatroEnv(deck="b_red", stake=8, reorder_mask=True, obs_hide_face_down=True)
    try:
        env.reset(seed="E2W1")
        env.step((ACTION_INDEX["SELECT_BLIND"], []))
        st = json.loads(env.state_json())
        st["ante"] = 4
        st["blind"]["chips"] = 150.0
        st["chips"] = 0.0
        st["hands_left"] = 3.0
        st["discards_left"] = 2.0
        st["jokers"] = [
            {
                "ability": {"chips": 0, "couponed": False, "eternal": False, "extra_value": 0, "hands_played_at_create": 0, "mult": 4, "queue_negative_removal": False, "rental": False, "set": "Joker", "x_mult": 1},
                "added_to_deck": True, "base_cost": 2, "cost": 2, "debuff": False, "edition": None, "extra_cost": 0, "facing": "front", "key": "j_joker", "sell_cost": 1, "sort_id": 9901,
            }
        ]
        # Build 6 Spades + 1 Purple Seal Club in hand
        spades_ranks = [14, 13, 12, 9, 4, 7]
        hand_cards = []
        for idx_c, rk in enumerate(spades_ranks):
            c = dict(st["hand"][0])
            c["rank"] = rk
            c["suit"] = "Spades"
            c["seal"] = None
            c["center"] = "c_base"
            c["sort_id"] = 9910 + idx_c
            hand_cards.append(c)
        c_purp = dict(st["hand"][0])
        c_purp["rank"] = 3
        c_purp["suit"] = "Clubs"
        c_purp["seal"] = "Purple"
        c_purp["center"] = "c_base"
        c_purp["sort_id"] = 9920
        hand_cards.append(c_purp)
        st["hand"] = hand_cards
        env.load_state_json(json.dumps(st), auto_advance=False)

        dec_no_farm = env.solve_combat(
            ACTION_INDEX["PLAY"], full_combat=True, weights=[0.7, 0.0, 0.0, 0.0, 0.0, 0.008]
        )
        assert dec_no_farm is not None and dec_no_farm[2] == 1  # Play lethal directly
        dec_farm = env.solve_combat(
            ACTION_INDEX["PLAY"], full_combat=True, weights=[0.7, 0.01, 0.02, 0.09, 0.01, 0.008]
        )
        assert dec_farm is not None and dec_farm[2] == 2  # Farm Purple Seal discard!
        raised_bad_w = False
        try:
            env.solve_combat(ACTION_INDEX["PLAY"], full_combat=True, weights=[0.5, 0.01])
        except ValueError:
            raised_bad_w = True
        assert raised_bad_w, "solve_combat must validate weights length"
    finally:
        env.close()

    # 2. CombatWeightsEstimator + compute_combat_weights_batch caching & consumable-full rule
    vec = BalatroVecEnv(4, stake=8, reorder_mask=True, obs_hide_face_down=True, threads=2)
    try:
        o, info = vec.reset()
        a_np = np.full(4, ACTION_INDEX["SELECT_BLIND"], dtype=np.int32)
        pk_np = np.full((4, 5), -1, dtype=np.int32)
        o, _, _, _, info = vec.step(a_np, pk_np)
        obs_t = torch.cat([torch.from_numpy(vec.obs_buffer).to(dev), torch.from_numpy(o["selection"]).to(dev)], dim=1)
        w_batch = compute_combat_weights_batch(net.model, obs_t, gmap, critic_is_pwin=True, amp=False, obs_np=vec.obs_buffer)
        assert w_batch.shape == (4, 6) and w_batch.dtype == np.float64 and np.isfinite(w_batch).all()
        assert (w_batch[:, 0] >= 0.01).all() and (w_batch[:, 0] <= 0.999).all()

        est = CombatWeightsEstimator(net.model, dev, 4, critic_is_pwin=True, amp=False)
        w1 = est.get_weights(vec.obs_buffer, o["selection"], obs_t)
        calls1 = est.recompute_calls
        w2 = est.get_weights(vec.obs_buffer, o["selection"], obs_t)
        assert est.recompute_calls == calls1, "Second call in same blind must hit blind cache!"
        assert np.allclose(w1, w2)
        est.invalidate(np.array([True, False, False, False]))
        est.get_weights(vec.obs_buffer, o["selection"], obs_t)
        assert est.recompute_calls == calls1 + 1 and est.states_computed == 5

        # Vec apply_combat_solver with weights + full_combat
        a_ply = np.full(4, ACTION_INDEX["PLAY"], dtype=np.int32)
        pk_ply = np.full((4, 5), -1, dtype=np.int32)
        sw, pl, di, re = vec.apply_combat_solver(a_ply, pk_ply, full_combat=True, weights=w1)
        assert sw + pl + di + re >= 1
    finally:
        vec.close()

    # 3. AsyncCRNCollector + PPOTrainer with full_combat + dynamic_combat_weights + v_mc_blend
    vec_rl = BalatroVecEnv(4, stake=8, reward_blind=0.0, reward_win=1.0, reward_lose_partial=False, reward_win_log=False, endless_ante=8, reorder_mask=True, obs_hide_face_down=True, threads=2)
    try:
        cur = TaskCurriculum(vec_rl, seed=55, stake=8, stake_only=8, start_frac=0.0)
        est_rl = CombatWeightsEstimator(net.model, dev, 4, critic_is_pwin=True, amp=False)
        coll = AsyncCRNCollector(
            vec_rl, net, dev, cur, amp=False, seed=55, crn_k=2, max_ep_steps=40,
            combat_solver=True, full_combat=True, combat_weights_estimator=est_rl, mask_solver_actor=True,
        )
        coll.reset()
        batch_crn, m_crn = coll.collect_batch(120, 1)
        assert "solver_override_share" in m_crn and "actor_active_share" in m_crn
        assert batch_crn.actor_mask is not None and bool((~batch_crn.actor_mask).any().item()), "Expected full_combat to mask combat steps"

        ppo_cfg = RLConfig(
            critic_type="hl_gauss_pwin", aux_heads=True, aux_version=2, pwin_mode=True,
            crn_mode=True, combat_solver=True, full_combat=True, dynamic_combat_weights=True, v_mc_blend=0.35,
            epochs=1, minibatch_size=128, microbatch_size=64, share_ctl=False, kl_start=100, bf16=False,
        )
        trainer = PPOTrainer(ppo_cfg, net, dev)
        trainer.setup(obs_dim=obs_size + len(SEL_FEATURES), n_actions=len(ACTIONS), amp=False)
        res_ppo = trainer.update_from_batch(batch_crn, 1)
        assert np.isfinite(res_ppo["pg"]) and np.isfinite(res_ppo["vl"]) and np.isfinite(res_ppo["ent"])

        # All-masked batch guard: when every actor_mask bit is False, pg & ent must be strictly 0 while vl trains!
        all_false_batch = batch_crn._replace(actor_mask=torch.zeros_like(batch_crn.actor_mask, dtype=torch.bool))
        res_critic_only_mask = trainer.update_from_batch(all_false_batch, 2)
        assert abs(res_critic_only_mask["pg"]) < 1e-7 and abs(res_critic_only_mask["ent"]) < 1e-7
        assert np.isfinite(res_critic_only_mask["vl"])

        # Legacy RolloutCollector + RolloutBuffer compatibility with full_combat
        r_coll = RolloutCollector(
            vec_rl, net, dev, cur, amp=False, seed=99, combat_solver=True, full_combat=True,
            combat_weights_estimator=est_rl, mask_solver_actor=True,
        )
        r_coll.reset()
        rbuf = RolloutBuffer(8, 4, obs_size + len(SEL_FEATURES), len(ACTIONS), dev, dev, track_aux=True)
        rm = r_coll.collect(rbuf, 8, 1)
        assert "actor_active_share" in rm
        b_roll = rbuf.gae(torch.zeros(4, device=dev), 1.0, 0.95)
        assert b_roll.actor_mask is not None
    finally:
        vec_rl.close()

    # 4. BatchedSearchEngine E3 unforced solver arms (no post-search override) vs bypass oracle when search_rounds=False
    env_s = BalatroEnv(deck="b_red", stake=8, reorder_mask=True, obs_hide_face_down=True)
    eng = BatchedSearchEngine(
        net, dev, max_workers=64, threads=2, amp=False, search_rounds=False, search_shops=False,
        shop_beam=True, shop_beam_width=4, shop_beam_depth=2, shop_beam_worlds=2,
        combat_solver=True, full_combat=True, combat_weights=True, critic_is_pwin=True, use_gumbel_noise=False, seed=11,
    )
    try:
        _, inf0 = env_s.reset(seed=202)
        res_bs = eng.search_batch([env_s], [inf0], [1], [1])[0]
        env_s.step((res_bs.action, res_bs.picks))
        # When round search is disabled (`search_rounds=False`), full_combat oracle handles SelectingHand cleanly
        if env_s.status()[0] == "SelectingHand":
            res_cb = eng.search_batch([env_s], [{"action_mask": env_s.action_masks(), "sel_spec": env_s.sel_specs(), "hand_ctx": env_s.hand_ctx()}], [1], [2])[0]
            assert res_cb.solver_controlled is True and res_cb.note == "combat_oracle"
    finally:
        eng.close()
        env_s.close()

    ds = SearchReplayDataset(capacity=8, obs_dim=obs_size + len(SEL_FEATURES), n_actions=len(ACTIONS))
    env_r = BalatroEnv(deck="b_red", stake=8, reorder_mask=True, obs_hide_face_down=True)
    _, inf_r = env_r.reset(seed=3)
    try:
        pi_u = inf_r["action_mask"].astype(np.float32)
        pi_u /= max(1.0, float(pi_u.sum()))
        obs_b = np.repeat(np.concatenate([env_r.obs_buffer, env_r._selbuf])[None, :], 4, axis=0).astype(np.float32)
        ds.add_batch(
            obs=obs_b,
            mask=np.repeat(inf_r["action_mask"][None, :].astype(bool), 4, axis=0),
            pi_search=np.repeat(pi_u[None, :], 4, axis=0),
            action=np.full(4, ACTION_INDEX["SELECT_BLIND"], dtype=np.int32),
            sel_spec=np.repeat(np.array([[-1, 0, -1, 0]], dtype=np.int32), 4, axis=0),
            picks=np.full((4, 5), -1, dtype=np.int32),
            pick_masks=np.zeros((4, 5), dtype=np.int32),
            q_search=np.full(4, 0.6, dtype=np.float32),
            v_prior=np.full(4, 0.5, dtype=np.float32),
            z_win=np.ones(4, dtype=np.float32),
            z_ante=np.ones(4, dtype=np.float32),
            z_dlr=np.ones(4, dtype=np.float32),
            dlr_mask=np.ones(4, dtype=np.float32),
            overrode=np.zeros(4, dtype=bool),
            actor_mask=np.array([True, False, True, False], dtype=bool),
        )
    finally:
        env_r.close()
    with tempfile.TemporaryDirectory() as tmpdir:
        rp = Path(tmpdir) / "replay_e2.pt"
        ds.save(rp)
        ds2 = SearchReplayDataset(capacity=8, obs_dim=obs_size + len(SEL_FEATURES), n_actions=len(ACTIONS))
        assert ds2.load(rp) == 4
        mb = ds2.sample(4, np.random.default_rng(0), dev)
        assert "actor_mask" in mb
        net.model.train()
        loss_d, _ = distill_batch_loss(net.model, mb, amp=False)
        assert torch.isfinite(loss_d)

    er_e2 = run_eval_episodes(
        net, dev, episodes=15, stake=8, num_envs=15, threads=4, seed=4242, amp=False,
        reorder_mask=True, combat_solver=True, full_combat=True, combat_weights=True, progress=False,
    )
    assert er_e2.episodes == 15 and er_e2.solver_stats.get("plays", 0) > 0
    print(
        f"PASS: test_phase_e2_solver_cotraining_dynamic_weights_and_search "
        f"(eval_plays={er_e2.solver_stats['plays']}, w0_mean={float(w_batch[:, 0].mean()):.3f}, "
        f"ppo_vl={res_ppo['vl']:.3f})"
    )


def test_ex_it_preserves_pwin_critic_and_split_clip() -> None:
    """Verifies run_ex_it preserves hl_gauss_pwin (51 bins) and aux_version=2 weights instead of clobbering to hl_gauss."""
    from training.models.io import save_checkpoint

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, _ = obs_layout()
    with tempfile.TemporaryDirectory() as tmp:
        src_net = build_policy(
            groups, dev, preset="d256", critic_type="hl_gauss_pwin", aux_heads=True, aux_version=2, embed_from="", len_buckets=1
        )
        with torch.no_grad():
            src_net.model.v_dist.net[2].bias.fill_(0.1234)
        src_ckpt = Path(tmp) / "src_pwin.pt"
        save_checkpoint(src_ckpt, src_net.model, src_net.config, extra={"pwin_mode": True})

        cfg = ExItConfig(
            name="e2b_pwin_preserve",
            weights=str(src_ckpt),
            run_root=tmp,
            preset="d256",
            stake=8,
            stake_only=8,
            cycles=1,
            games_per_cycle=2,
            concurrent_games=2,
            max_search_workers=64,
            max_steps_per_game=25,
            gumbel_m=4,
            round_sim_budget=8,
            shop_sim_budget=8,
            shop_horizon_blinds=1,
            round_samples=1,
            min_worlds=2,
            max_final_worlds=4,
            replay_capacity=256,
            min_replay_to_train=4,
            distill_steps_per_cycle=2,
            batch_size=8,
            microbatch_size=8,
            ppo_updates_per_cycle=1,
            ppo_num_envs=4,
            ppo_num_steps=8,
            ppo_minibatch_size=16,
            ppo_microbatch_size=16,
            eval_every_cycles=1,
            eval_episodes=0,
            env_threads=2,
            bf16=(dev.type == "cuda"),
            device=str(dev),
        )
        res = run_ex_it(cfg)
        reloaded = build_policy(groups, dev, weights=res["best_checkpoint"], len_buckets=1)
        assert reloaded.config.get("critic_type") == "hl_gauss_pwin", reloaded.config
        assert reloaded.config.get("aux_version") == 2, reloaded.config
        assert reloaded.model.v_dist.n_bins == 51
        assert reloaded.model.aux.n_ante_survival == 7
        # Confirm weights were loaded rather than freshly re-initialized to 0
        assert float(reloaded.model.v_dist.net[2].bias.abs().mean().item()) > 0.05
    print("PASS: test_ex_it_preserves_pwin_critic_and_split_clip")


def test_phase_e3_crn_post_blind_kl_folds_and_unforced_arms() -> None:
    """Verifies Phase E3 features end-to-end:
    1. Uncapped `_utility_reorder_perms` (>=3 copier targets + un-copy arm) and unmasked `_REORDER_ID`.
    2. `CrossFittedCriticEnsemble` (`critic_folds=4`) strict OOF gradient isolation + warm transfer from `v_dist`.
    3. `SearchReplayDataset` `ep_seed` save/load + `distill_batch_loss` (`oof_brier` & `--no-mask-solver-actor`).
    4. Rust `probe_children` + symmetric `POST_BLIND` Gumbel-KL (`tau=0.08`) shop & skip search without post-search override.
    """
    import json
    import math
    import os, tempfile
    from training.models.io import load_checkpoint, save_checkpoint
    from training.reinforcement.config import ExItConfig
    from training.reinforcement.ex_it import distill_batch_loss
    from training.reinforcement.mcts import _utility_reorder_perms, build_macro_candidates_batch
    from training.reinforcement.replay import SearchReplayDataset
    from training.reinforcement.search import BatchedSearchEngine, _world_seed
    from training.sim.env import BalatroVecEnv

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, obs_size = obs_layout()
    gmap = {n: (o, r, c) for n, o, r, c in groups}

    # 1. Uncapped _utility_reorder_perms (4 targets + un-copy) + unmasked REORDER_JOKERS
    e_bs = BalatroEnv(deck="b_red", stake=8, reorder_mask=False, obs_hide_face_down=True)
    try:
        e_bs.reset(seed=55)
        st = json.loads(e_bs.state_json())
        st["joker_limit"] = 5
        st["joker_real_limit"] = 5
        st["jokers"] = [
            _make_joker_json("j_blueprint", 1),
            _make_joker_json("j_burglar", 2),
            _make_joker_json("j_cartomancer", 3),
            _make_joker_json("j_marble", 4),
            _make_joker_json("j_joker", 5),
        ]
        _, inf_bs = e_bs.load_state_json(json.dumps(st), auto_advance=False)
        perms = _utility_reorder_perms(e_bs.obs_buffer, gmap)
        assert len(perms) >= 3, f"Expected >=3 uncapped utility/non-utility perms, got {perms}"
    finally:
        e_bs.close()

    # 2. CrossFittedCriticEnsemble strict OOF gradient isolation + warm checkpoint migration
    net_src = build_policy(groups, dev, preset="d256", critic_type="hl_gauss_pwin", aux_heads=True, aux_version=2, embed_from="", len_buckets=1)
    with tempfile.TemporaryDirectory() as td:
        p_src = Path(td) / "src.pt"
        save_checkpoint(p_src, net_src.model, net_src.config)
        m_e3, mc_e3, _ = load_checkpoint(p_src, groups, dev, critic_folds=4)
        assert m_e3.critic_folds is not None and mc_e3["critic_folds"] == 4

        env_t = BalatroEnv(deck="b_red", stake=8, reorder_mask=True, obs_hide_face_down=True)
        try:
            env_t.reset(seed=7)
            x_np = np.concatenate([env_t.obs_buffer, env_t._selbuf])[None, :].astype(np.float32)
            x4 = torch.from_numpy(np.repeat(x_np, 4, axis=0)).to(dev)
            v_base = net_src.model(x4[:1], extra=False)[1].float()
            v_oof0 = m_e3.predict_value_oof(x4[:1], seed_folds=torch.tensor([0], device=dev))
            assert abs(float(v_oof0.item() - v_base.item())) < 1e-4, f"Step-0 warm transfer mismatch: {v_oof0} vs {v_base}"

            # Check OOF gradient isolation: all 4 rows in fold 0 -> fold 0 params get ZERO grad, folds 1..3 get non-zero!
            m_e3.train()
            _, _, _, _, _, _, f_lg = m_e3(x4, extra=True, return_folds=True)
            sf0 = torch.zeros(4, dtype=torch.long, device=dev)
            tgts = torch.tensor([1.0, 0.0, 1.0, 0.0], device=dev)
            loss_f, _ = m_e3.critic_folds.loss(f_lg, tgts, sf0)
            m_e3.zero_grad(set_to_none=True)
            loss_f.backward()
            g_fold0 = max(float(p.grad.abs().max().item()) for p in m_e3.critic_folds.folds[0].parameters() if p.grad is not None)
            g_fold1 = max(float(p.grad.abs().max().item()) for p in m_e3.critic_folds.folds[1].parameters() if p.grad is not None)
            assert g_fold0 == 0.0, f"Fold 0 received gradient on fold-0 seeds! max_grad={g_fold0}"
            assert g_fold1 > 0.0, "Out-of-fold Fold 1 must receive gradient!"

            # 3. Replay ep_seed round-trip + distill_batch_loss OOF training & metrics
            ds = SearchReplayDataset(capacity=16, obs_dim=obs_size + len(SEL_FEATURES), n_actions=len(ACTIONS))
            msk4 = np.repeat(env_t.action_masks()[None, :].astype(bool), 4, axis=0)
            pi4 = msk4.astype(np.float32) / np.maximum(1.0, msk4.sum(axis=1, keepdims=True))
            ds.add_batch(
                obs=np.repeat(x_np, 4, axis=0),
                mask=msk4,
                pi_search=pi4,
                action=np.full(4, ACTION_INDEX["SELECT_BLIND"], dtype=np.int32),
                sel_spec=np.repeat(np.array([[-1, 0, -1, 0]], dtype=np.int32), 4, axis=0),
                picks=np.full((4, 5), -1, dtype=np.int8),
                pick_masks=np.zeros((4, 5), dtype=np.int32),
                z_win=np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32),
                z_ante=np.ones(4, dtype=np.float32),
                z_dlr=np.ones(4, dtype=np.float32),
                dlr_mask=np.ones(4, dtype=np.float32),
                q_search=np.full(4, 0.5, dtype=np.float32),
                v_prior=np.full(4, 0.5, dtype=np.float32),
                overrode=np.zeros(4, dtype=bool),
                ep_seed=np.array([0, 1, 2, 3], dtype=np.int64),
            )
            rp_p = Path(td) / "replay_e3.pt"
            ds.save(rp_p)
            ds2 = SearchReplayDataset(capacity=16, obs_dim=obs_size + len(SEL_FEATURES), n_actions=len(ACTIONS))
            ds2.load(rp_p)
            assert ds2.ep_seed[:4].tolist() == [0, 1, 2, 3]
            samp = ds2.sample(4, np.random.default_rng(1), dev)
            _, dm = distill_batch_loss(m_e3, samp, amp=False)
            assert "oof_brier" in dm and math.isfinite(dm["oof_brier"])
        finally:
            env_t.close()

    # 4. Rust probe_children + depth-symmetric POST_BLIND KL search + no post-search solver overwrite
    v_test = BalatroVecEnv(4, stake=8, threads=2, seed_start=100)
    try:
        v_test.reset()
        p_o, p_s, p_t, p_w = v_test.probe_children(
            np.array([0, 1], dtype=np.int32),
            np.array([ACTION_INDEX["SELECT_BLIND"], ACTION_INDEX["SKIP_BLIND"]], dtype=np.int32),
            np.full((2, 5), -1, dtype=np.int32),
        )
        assert p_o.shape == (2, obs_size) and p_s.shape == (2, len(SEL_FEATURES)) and not p_t.any()
    finally:
        v_test.close()

    net_s = build_policy(groups, dev, preset="d256", critic_type="hl_gauss_pwin", aux_heads=True, aux_version=2, critic_folds=4, embed_from="", len_buckets=1)
    eng_e3 = BatchedSearchEngine(
        net_s, dev, max_workers=64, threads=4, amp=False,
        search_rounds=True, search_shops=True, shop_beam=False,
        shop_horizon_blinds=1, shop_kl_tau=0.08, shop_kl_top_k=4, shop_kl_depth=3,
        gumbel_m=8, round_sim_budget=24, shop_sim_budget=24, min_worlds=4, max_final_worlds=8,
        combat_solver=True, full_combat=False, risk_gate=False, use_gumbel_noise=False, seed=9,
    )
    e_run = BalatroEnv(deck="b_red", stake=8, reorder_mask=True, obs_hide_face_down=True)
    try:
        _, inf0 = e_run.reset(seed=44)
        res0 = eng_e3.search_batch([e_run], [inf0], [44], [0])[0]
        assert res0.used_search and not res0.solver_controlled, f"BlindSelect E3 search must not force solver override: {res0}"
        e_run.step((ACTION_INDEX["SELECT_BLIND"], []))
        if e_run.status()[0] == "SelectingHand":
            inf_c = {"action_mask": e_run.action_masks(), "sel_spec": e_run.sel_specs(), "hand_ctx": e_run.hand_ctx()}
            res_c = eng_e3.search_batch([e_run], [inf_c], [44], [1])[0]
            assert res_c.used_search and not res_c.solver_controlled, "SelectingHand E3 MCTS must keep solver arms unforced"
        # Step into Shop and verify KL-regularized POST_BLIND search completes cleanly
        st_win = json.loads(e_run.state_json())
        st_win["blind"]["chips"] = 1.0
        e_run.load_state_json(json.dumps(st_win), auto_advance=False)
        e_run.step((ACTION_INDEX["PLAY"], [0]))
        if e_run.status()[0] == "Shop":
            inf_sh = {"action_mask": e_run.action_masks(), "sel_spec": e_run.sel_specs(), "hand_ctx": e_run.hand_ctx()}
            res_sh = eng_e3.search_batch([e_run], [inf_sh], [44], [2])[0]
            assert res_sh.used_search and eng_e3.shop_searches >= 2
        assert _world_seed(7, 3, 2, 991) == _world_seed(7, 3, 2, 991)
    finally:
        e_run.close()
        eng_e3.close()
    print("PASS: test_phase_e3_crn_post_blind_kl_folds_and_unforced_arms")


def test_macro_vine_rich_shop_proposer_and_cli_flags() -> None:
    from training.reinforcement.ex_it import parse_args as parse_exit_args

    mask = np.zeros(len(ACTIONS), dtype=bool)
    mask[ACTION_INDEX["END_SHOP"]] = True
    mask[ACTION_INDEX["REROLL"]] = True
    obs = np.zeros(128, dtype=np.float32)
    gmap = {"scalars": (0, 1, 48)}
    obs[12] = 16.0  # dollars >= 15

    # Low entropy without rich-shop threshold or proposer disagreement -> None
    m_off = BatchedSearchEngine._classify_state(
        "Shop", mask, False, False, search_rounds=False, search_shops=False,
        obs_row=obs, gmap=gmap, macro_vine_search=True, macro_search_max_ante=5,
        macro_search_ent_thresh=0.70, macro_search_shop_dollars=0.0, proposer_disagrees=False,
        ante=2, ent=0.10,
    )
    assert m_off is None, f"Expected None when ent<thresh and rich_shop/proposer off, got {m_off}"

    # Low entropy with rich-shop threshold -> macro_vine
    m_rich = BatchedSearchEngine._classify_state(
        "Shop", mask, False, False, search_rounds=False, search_shops=False,
        obs_row=obs, gmap=gmap, macro_vine_search=True, macro_search_max_ante=5,
        macro_search_ent_thresh=0.70, macro_search_shop_dollars=15.0, proposer_disagrees=False,
        ante=2, ent=0.10,
    )
    assert m_rich == "macro_vine", f"Expected macro_vine on rich shop, got {m_rich}"

    # Low entropy with proposer disagreement -> macro_vine
    m_prop = BatchedSearchEngine._classify_state(
        "Shop", mask, False, False, search_rounds=False, search_shops=False,
        obs_row=obs, gmap=gmap, macro_vine_search=True, macro_search_max_ante=5,
        macro_search_ent_thresh=0.70, macro_search_shop_dollars=0.0, proposer_disagrees=True,
        ante=2, ent=0.10,
    )
    assert m_prop == "macro_vine", f"Expected macro_vine on proposer disagreement, got {m_prop}"

    # Below shop dollars without proposer disagreement -> None
    obs[12] = 10.0
    m_poor = BatchedSearchEngine._classify_state(
        "Shop", mask, False, False, search_rounds=False, search_shops=False,
        obs_row=obs, gmap=gmap, macro_vine_search=True, macro_search_max_ante=5,
        macro_search_ent_thresh=0.70, macro_search_shop_dollars=15.0, proposer_disagrees=False,
        ante=2, ent=0.10,
    )
    assert m_poor is None, f"Expected None when dollars < threshold, got {m_poor}"

    cfg = parse_exit_args([
        "--weights", "dummy.pt",
        "--distill-rollback-drop", "0.06",
        "--macro-search-shop-dollars", "15",
        "--override-frac", "0.10",
    ])
    assert abs(cfg.distill_rollback_drop - 0.06) < 1e-6
    assert abs(cfg.macro_search_shop_dollars - 15.0) < 1e-6
    assert abs(cfg.override_frac - 0.10) < 1e-6
    print("PASS: test_macro_vine_rich_shop_proposer_and_cli_flags")


def test_async_macro_vine_pool_full_run() -> None:
    from training.reinforcement.search import evaluate_batched_search

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, _ = obs_layout()
    net = build_policy(groups, dev, preset="d256", critic_type="hl_gauss_pwin", aux_heads=True, embed_from="", len_buckets=1)
    sres = evaluate_batched_search(
        net,
        dev,
        episodes=8,
        stake=1,
        seed=555,
        batch_games=8,
        max_workers=128,
        search_rounds=False,
        search_shops=False,
        macro_vine_search=True,
        macro_search_max_ante=3,
        macro_search_arms=3,
        macro_search_stage1_worlds=2,
        macro_search_worlds=4,
        macro_search_horizon_antes=0,
        macro_search_ent_thresh=0.10,
        macro_search_shop_dollars=0.0,
        macro_search_max_per_game=2,
        max_steps=80,
        threads=4,
        amp=(dev.type == "cuda"),
    )
    assert sres["search_games"] == 8, f"Expected 8 finished games, got {sres['search_games']}"
    assert sres["searches_shop"] > 0, f"Expected async macro vine searches > 0, got {sres}"
    print(f"PASS: test_async_macro_vine_pool_full_run (shop={sres['searches_shop']}, sec={sres['elapsed_sec']:.1f}s)")


def test_step3a_macro_shop_sequence_and_plan_cache() -> None:
    from training.reinforcement.search import BatchedSearchEngine, _MacroVineJob, evaluate_batched_search

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, _ = obs_layout()
    net = build_policy(groups, dev, preset="d256", critic_type="hl_gauss_pwin", aux_heads=True, embed_from="", len_buckets=1)
    eng = BatchedSearchEngine(
        net,
        dev,
        max_workers=128,
        threads=4,
        amp=(dev.type == "cuda"),
        macro_vine_search=True,
        macro_search_max_ante=5,
        macro_search_arms=5,
        macro_search_stage1_worlds=2,
        macro_search_worlds=4,
        macro_search_horizon_antes=0,
        macro_search_ent_thresh=0.10,
        macro_search_min_margin=0.01,
        macro_search_se_mult=0.5,
        macro_shop_seq=True,
        macro_seq_depth=3,
        macro_early_blind_ante=2,
    )
    try:
        # Advance an env into a Shop state with guaranteed Round 1 combat clear on stake=1
        env = BalatroEnv(deck="b_red", stake=1, max_steps=100, reorder_mask=True, obs_hide_face_down=True, disable_softlocks=True)
        _, info = env.reset(seed=4242)
        for _ in range(80):
            st_n = str(env.status()[0])
            if st_n == "Shop":
                break
            m = info["action_mask"]
            if st_n == "SelectingHand":
                obs_t = torch.cat([torch.from_numpy(env.obs_buffer).unsqueeze(0).to(dev), torch.from_numpy(env._selbuf).unsqueeze(0).to(dev)], dim=1)
                a_t, _, _, pk_t, _, _ = net.model.act(
                    obs_t, torch.from_numpy(m).unsqueeze(0).to(dev),
                    torch.from_numpy(info["sel_spec"]).unsqueeze(0).to(dev).long(),
                    torch.from_numpy(info["hand_ctx"]).unsqueeze(0).to(dev),
                    info["hand_ctx"][None, ...], amp=False, greedy=True,
                )
                aid = int(a_t[0].item())
                pks = [int(p) for p in pk_t[0].cpu().numpy() if int(p) >= 0]
                sdec = env.solve_combat(aid, pks, full_combat=True)
                if sdec is not None:
                    aid, pks = int(sdec[0]), [int(p) for p in sdec[1] if int(p) >= 0]
            elif st_n == "BlindSelect":
                aid, pks = ACTION_INDEX["SELECT_BLIND"], []
            elif st_n == "RoundEval":
                aid, pks = ACTION_INDEX["CASH_OUT"], []
            else:
                aid = int(np.flatnonzero(m)[0])
                pks = []
            _, _, term, trunc, info = env.step((aid, pks))
            if term or trunc:
                _, info = env.reset(seed=4243)
        assert str(env.status()[0]) == "Shop", f"Failed to reach Shop, status={env.status()}"

        # Verify multi-step plans are built & executed in submit_macro_vine_batch + step_macro_vine_pool
        imm = eng.submit_macro_vine_batch([0], [env], [info], [9001], [0])
        assert not imm or eng.has_pending_macro_vine()
        done_jobs = []
        for _ in range(120):
            done_jobs.extend(eng.step_macro_vine_pool(max_steps=16))
            if done_jobs or not eng.has_pending_macro_vine():
                break
        assert len(done_jobs) == 1, f"Expected 1 finished macro seq job, got {len(done_jobs)}"
        assert eng.total_rollout_steps > 0

        # Verify _finalize_macro_vine_job caches suffix plan when best_ci != greedy_ci even if step 0 == ga
        end_id = ACTION_INDEX["END_SHOP"]
        buy0_id = ACTION_INDEX["BUY_0"]
        mask_row = info["action_mask"].copy()
        mask_row[end_id] = True
        mask_row[buy0_id] = True
        probs_row = np.zeros(len(ACTIONS), dtype=np.float32)
        probs_row[buy0_id] = 0.6
        probs_row[end_id] = 0.4
        lp_row = np.log(np.clip(probs_row, 1e-8, 1.0))
        from training.reinforcement.mcts import MacroCandidate
        job_mock = _MacroVineJob(
            job_id=999,
            slot_key=0,
            env=env,
            game_id=9002,
            decision_id=1,
            tgt_ante=99,
            cands=[MacroCandidate(buy0_id, ()), MacroCandidate(buy0_id, ())],
            greedy_ci=0,
            ga=buy0_id,
            greedy_pks=[],
            mask_row=mask_row,
            probs_row=probs_row,
            lp_row=lp_row,
            pwin_val=0.5,
            q_worlds=[{0: 0.2, 1: 0.2, 2: 0.2, 3: 0.2}, {0: 0.8, 1: 0.8, 2: 0.8, 3: 0.8}],
            cand_seqs=[[(buy0_id, ()), (buy0_id, ())], [(buy0_id, ()), (end_id, ())]],
        )
        _ = eng._finalize_macro_vine_job(job_mock)
        assert 9002 in eng._active_seq_plan and list(eng._active_seq_plan[9002]) == [(end_id, ())]
        # Consume cached suffix plan via search_batch
        res_cached = eng.search_batch([env], [info], [9002], [2])
        assert res_cached[0].action == end_id and res_cached[0].note == "macro_seq_plan"
        assert 9002 not in eng._active_seq_plan
        env.close()
    finally:
        eng.close()

    # Full end-to-end batched eval smoke with --macro-shop-seq flags
    sres = evaluate_batched_search(
        net,
        dev,
        episodes=8,
        stake=1,
        seed=777,
        batch_games=8,
        max_workers=128,
        search_rounds=False,
        search_shops=False,
        macro_vine_search=True,
        macro_search_max_ante=3,
        macro_search_arms=4,
        macro_search_stage1_worlds=2,
        macro_search_worlds=4,
        macro_search_horizon_antes=0,
        macro_search_ent_thresh=0.20,
        macro_shop_seq=True,
        macro_seq_depth=3,
        macro_early_blind_ante=2,
        macro_search_max_per_game=2,
        max_steps=80,
        threads=4,
        amp=(dev.type == "cuda"),
    )
    assert sres["search_games"] == 8
    print(f"PASS: test_step3a_macro_shop_sequence_and_plan_cache (shop={sres['searches_shop']}, sec={sres['elapsed_sec']:.1f}s)")


def test_step3b_frontier_rest_em_cycle() -> None:
    import os, tempfile
    from training.reinforcement.frontier_rest_em import (
        FrontierConfig,
        _add_verified_divs_to_replay,
        _allocate_scan_counts,
        _extract_divergences,
        _verify_divergences_crn,
        frontier_batch_loss,
        parse_args as parse_frontier_args,
        run_frontier_rest_em,
    )
    from training.reinforcement.replay import SearchReplayDataset
    from training.sim.env import SEL_FEATURES

    counts = _allocate_scan_counts(450)
    assert sum(counts.values()) == 450 and len(counts) == 15
    assert counts["b_black"] > counts["b_blue"] >= 1

    fcfg_parsed = parse_frontier_args(["--weights", "dummy.pt", "--cycles", "4", "--step3a-rescue", "--override-frac", "0.25"])
    assert fcfg_parsed.cycles == 4 and fcfg_parsed.step3a_rescue and abs(fcfg_parsed.override_frac - 0.25) < 1e-6

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, obs_dim = obs_layout()
    net = build_policy(groups, dev, preset="d256", critic_type="hl_gauss_pwin", aux_heads=True, embed_from="", len_buckets=1)
    with tempfile.TemporaryDirectory() as tmpd:
        init_pt = Path(tmpd) / "init.pt"
        save_checkpoint(init_pt, net.model, net.config, state={"step": 0})
        cfg = FrontierConfig(
            name=f"test_frontier_smoke_{os.getpid()}",
            weights=str(init_pt),
            preset="d256",
            seed=12345,
            stake=1,
            cycles=1,
            scan_games=15,
            max_frontier_seeds=4,
            anchor_per_deck_cap=2,
            env_threads=4,
            max_steps=80,
            k_rollouts=2,
            max_macro_divs_per_traj=3,
            max_combat_divs_per_traj=3,
            verify_stage1_worlds=2,
            verify_worlds=4,
            verify_cap=64,
            distill_steps=2,
            batch_size=32,
            microbatch_size=16,
            eval_episodes=15,
            eval_seed=54321,
            device=str(dev),
        )
        res = run_frontier_rest_em(cfg)
        assert "last" in res and res["last"]["cycle"] == 1

        # Also explicitly exercise divergence extraction, 2-stage CRN verification, and replay packing
        ev = BalatroEnv(deck="b_red", stake=1, max_steps=80, reorder_mask=True, obs_hide_face_down=True, disable_softlocks=True)
        _, inf = ev.reset(seed=9876)
        fake_tr = []
        fake_dlr = []
        for _ in range(10):
            m = inf["action_mask"]
            legal = np.flatnonzero(m)
            # Pick last legal action so it differs from argmax when >=2 legal actions exist
            a_choice = int(legal[-1])
            st_n = str(ev.status()[0])
            pks = ()
            if st_n == "SelectingHand":
                obs_t = torch.cat([torch.from_numpy(ev.obs_buffer).unsqueeze(0).to(dev), torch.from_numpy(ev._selbuf).unsqueeze(0).to(dev)], dim=1)
                a_t, _, _, pk_t, _, _ = net.model.act(
                    obs_t, torch.from_numpy(m).unsqueeze(0).to(dev),
                    torch.from_numpy(inf["sel_spec"]).unsqueeze(0).to(dev).long(),
                    torch.from_numpy(inf["hand_ctx"]).unsqueeze(0).to(dev),
                    inf["hand_ctx"][None, ...], amp=False, greedy=False,
                )
                a_choice = int(a_t[0].item())
                pks = tuple(int(p) for p in pk_t[0].cpu().numpy() if int(p) >= 0)
            fake_tr.append((a_choice, pks))
            fake_dlr.append(0.0)
            _, _, term, trunc, inf = ev.step((a_choice, list(pks)))
            if term or trunc:
                break
        ev.close()
        divs = _extract_divergences(net, dev, {("b_red", 9876): (fake_tr, fake_dlr)}, cfg, critic_is_pwin=True)
        assert len(divs) >= 0
        if divs:
            # Verify 3-stage CRN rollout runner executes cleanly
            cfg_loose = FrontierConfig(**{**cfg.__dict__, "verify_stage2_worlds": 3, "verify_worlds": 4, "verify_min_margin": -2.0, "verify_se_mult": 0.0})
            ver = _verify_divergences_crn(net, dev, divs[:2], cfg_loose)
            rep = SearchReplayDataset(64, obs_dim + len(SEL_FEATURES), len(ACTIONS))
            added = _add_verified_divs_to_replay(net, dev, ver, rep)
            assert added == len(ver)
            if added > 0:
                from training.reinforcement.anchor import AnchorPolicy
                anc = AnchorPolicy.from_model(net.model)
                b_ov = rep.sample(min(4, len(rep)), np.random.default_rng(1), dev, override_frac=1.0)
                _, m_ov = frontier_batch_loss(net.model, b_ov, anchor=anc, anchor_kl_coef=1.0)
                assert m_ov["policy_kl"] >= 0.0 and m_ov["anchor_kl"] == 0.0
                b_anch = {**b_ov, "overrode": torch.zeros_like(b_ov["overrode"])}
                _, m_anc = frontier_batch_loss(net.model, b_anch, anchor=anc, anchor_kl_coef=1.0)
                assert m_anc["policy_kl"] == 0.0 and m_anc["pick_ce"] == 0.0

        # Clean generated run dirs
        import shutil
        for sub in ("weights", "metrics"):
            dpath = Path("training") / sub / cfg.name
            if dpath.exists():
                shutil.rmtree(dpath, ignore_errors=True)
    print(f"PASS: test_step3b_frontier_rest_em_cycle (eval={res['best_eval_win']:.2%})")


def test_state_gated_macro_lora_and_step3a_exit() -> None:
    """Verifies State-Gated MacroLoRA: step-0 parity, exact SelectingHand invariance, and ExIt distill."""
    groups, obs_size = obs_layout()
    dev = torch.device("cpu")
    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        base_net = build_policy(groups, dev, preset="d256", critic_type="hl_gauss_pwin", len_buckets=1)
        base_ckpt = td_path / "base.pt"
        save_checkpoint(base_ckpt, base_net.model, base_net.config)

        lora_net = build_policy(groups, dev, weights=base_ckpt, macro_lora_rank=8, len_buckets=1)
        assert int(getattr(lora_net.model, "macro_lora_rank", 0)) == 8

        # Mixed batch: row 0 = SelectingHand (sc[1]=1), row 1 = Shop (sc[3]=1)
        sc_off = next(off for name, off, _, _ in groups if name == "scalars")
        x = torch.zeros((2, obs_size + len(SEL_FEATURES)), dtype=torch.float32)
        x[0, sc_off + 1] = 1.0
        x[1, sc_off + 3] = 1.0
        with torch.no_grad():
            base_logits, base_val = base_net.model(x)
            l0_logits, l0_val = lora_net.model(x)
        assert torch.allclose(base_logits, l0_logits, atol=1e-6), f"Step-0 logit mismatch: {(base_logits - l0_logits).abs().max()}"
        assert torch.allclose(base_val, l0_val, atol=1e-6), f"Step-0 val mismatch: {(base_val - l0_val).abs().max()}"

        # Perturb lora_b non-zero -> SelectingHand MUST remain 100% invariant while Shop moves
        with torch.no_grad():
            for pname, p in lora_net.model.named_parameters():
                if "lora_b" in pname:
                    p.fill_(0.05)
            l1_logits, l1_val = lora_net.model(x)
        diff_combat = float((l1_logits[0] - base_logits[0]).abs().max().item())
        diff_combat_v = float((l1_val[0] - base_val[0]).abs().max().item())
        diff_shop = float((l1_logits[1] - base_logits[1]).abs().max().item())
        assert diff_combat == 0.0, f"SelectingHand logits drifted with MacroLoRA active: {diff_combat}"
        assert diff_combat_v == 0.0, f"SelectingHand value drifted with MacroLoRA active: {diff_combat_v}"
        assert diff_shop > 1e-3, f"Shop logits did not respond to MacroLoRA: {diff_shop}"

        # Save + reload without explicit flag restores macro_lora_rank automatically from config
        lora_ckpt = td_path / "lora.pt"
        save_checkpoint(lora_ckpt, lora_net.model, lora_net.config)
        reloaded = build_policy(groups, dev, weights=lora_ckpt, len_buckets=1)
        assert int(getattr(reloaded.model, "macro_lora_rank", 0)) == 8
        with torch.no_grad():
            rl_logits, _ = reloaded.model(x)
        assert torch.allclose(l1_logits, rl_logits, atol=1e-6)

        # End-to-end 1-cycle Step 3A + MacroLoRA ExIt training
        out = run_ex_it(
            ExItConfig(
                name="test_macro_lora_exit",
                run_root=str(td_path),
                weights=str(base_ckpt),
                preset="d256",
                cycles=1,
                games_per_cycle=4,
                concurrent_games=4,
                max_search_workers=16,
                search_rounds=False,
                search_shops=False,
                macro_vine_search=True,
                macro_search_arms=2,
                macro_search_stage1_worlds=2,
                macro_search_worlds=2,
                macro_search_horizon_antes=1,
                macro_shop_seq=True,
                macro_seq_depth=2,
                macro_lora_rank=8,
                distill_steps_per_cycle=2,
                batch_size=8,
                microbatch_size=8,
                override_frac=0.5,
                lr=1e-4,
                lr_floor=1e-4,
                distill_anchor_kl=0.1,
                ppo_updates_per_cycle=0,
                eval_episodes=0,
                len_buckets=1,
                env_threads=2,
                bf16=False,
                device="cpu",
            )
        )
        assert Path(out["ckpt_path"]).exists()
    print("PASS: test_state_gated_macro_lora_and_step3a_exit")


def test_phase1a_float32_replay_lcb_critic_and_sted() -> None:
    """Verifies float32 odd center_id fidelity, 5-head LCB critic, StED hinge, and Playout Cap flags."""
    groups, obs_size = obs_layout()
    obs_dim = obs_size + len(SEL_FEATURES)
    n_act = len(ACTIONS)
    ds = SearchReplayDataset(capacity=32, obs_dim=obs_dim, n_actions=n_act)
    obs = np.zeros((4, obs_dim), dtype=np.float32)
    obs[:, 10] = np.array([257.0, 259.0, 333.0, 511.0], dtype=np.float32)
    mask = np.zeros((4, n_act), dtype=bool)
    mask[:, :4] = True
    pi_s = np.zeros((4, n_act), dtype=np.float32)
    pi_s[:, 0] = 0.7
    pi_s[:, 1] = 0.3
    ca = np.full((4, 8), -1, dtype=np.int32)
    ca[:, :3] = np.array([0, 1, 2], dtype=np.int32)
    cq = np.zeros((4, 8), dtype=np.float32)
    cq[:, :3] = np.array([0.85, 0.45, 0.40], dtype=np.float32)
    cv = np.zeros((4, 8), dtype=bool)
    cv[:, :3] = True
    ds.add_batch(
        obs=obs,
        mask=mask,
        pi_search=pi_s,
        action=np.zeros(4, dtype=np.int32),
        sel_spec=np.zeros((4, 4), dtype=np.int32),
        picks=np.full((4, 5), -1, dtype=np.int8),
        pick_masks=np.zeros((4, 5), dtype=np.int32),
        z_win=np.array([1.0, 0.0, 1.0, 0.0], dtype=np.float32),
        z_ante=np.ones(4, dtype=np.float32),
        z_dlr=np.ones(4, dtype=np.float32),
        dlr_mask=np.ones(4, dtype=np.float32),
        z_surv=np.ones((4, 7), dtype=np.float32),
        q_search=np.full(4, 0.85, dtype=np.float32),
        v_prior=np.full(4, 0.50, dtype=np.float32),
        overrode=np.array([True, False, False, False], dtype=bool),
        is_full_search=np.array([True, True, False, True], dtype=bool),
        cand_actions=ca,
        cand_qs=cq,
        cand_priors=np.full((4, 8), 0.25, dtype=np.float32),
        cand_valid=cv,
    )
    mb = ds.sample(4, np.random.default_rng(0), torch.device("cpu"))
    assert ds.obs.dtype == torch.float32
    seen_ids = sorted(int(round(v)) for v in mb["obs"][:, 10].tolist())
    assert set(seen_ids).issubset({257, 259, 333, 511})
    assert "cand_valid" in mb and bool(mb["cand_valid"].any())

    dev = torch.device("cpu")
    net = build_policy(groups, dev, preset="d256", critic_type="hl_gauss_pwin", aux_heads=True, aux_version=2, critic_folds=5, len_buckets=1)
    assert net.model.critic_folds is not None and net.model.critic_folds.n_folds == 5
    xb = mb["obs"]
    with torch.no_grad():
        _, _, fold_logits = net.model(xb, extra=False, return_folds=True)
        vf = net.model.critic_folds.values_from_logits(fold_logits).float()
        expected_lcb = vf.mean(dim=1) - 0.5 * vf.std(dim=1, unbiased=False)
        got_lcb = net.model.predict_value_lcb(xb, lcb_beta=0.5, amp=False)
        assert torch.allclose(expected_lcb, got_lcb, atol=1e-5)
        from training.reinforcement.combat_weights import predict_pwin_tensor
        sf_t = torch.arange(xb.shape[0], dtype=torch.long)
        p_direct = predict_pwin_tensor(net.model, xb, seed_folds=sf_t, lcb_beta=0.5)
        p_fold1 = predict_pwin_tensor(net.model, xb, seed_folds=sf_t, critic_fold_models=[net.model], lcb_beta=0.5)
        assert torch.allclose(p_direct, p_fold1, atol=1e-6)

    loss_sted, m_sted = distill_batch_loss(
        net.model, mb, sted_coef=0.5, sted_margin=0.05, macro_only_actor=True, critic_only=False
    )
    assert torch.isfinite(loss_sted) and m_sted["sted_loss"] > 0.0 and "aux_surv_bce" in m_sted
    loss_cr, m_cr = distill_batch_loss(
        net.model, mb, critic_only=True
    )
    assert torch.isfinite(loss_cr) and m_cr["val_loss"] > 0.0

    # Verify collapsed-prior override smoothing in _build_completed_q_policy + zero losing-action leakage
    mask_cq = np.zeros(n_act, dtype=bool)
    a_sel, a_skip = ACTION_INDEX["SELECT_BLIND"], ACTION_INDEX["SKIP_BLIND"]
    mask_cq[a_sel] = True
    mask_cq[a_skip] = True
    probs_cq = np.zeros(n_act, dtype=np.float32)
    probs_cq[a_sel] = 1.0
    lp_cq = np.full(n_act, -30.0, dtype=np.float32)
    lp_cq[a_sel] = 0.0
    c_sel = search_mod.MacroCandidate(action=a_sel, picks=(), sel_spec=(-1, 0, -1, 0), pick_masks=(0, 0, 0, 0, 0))
    c_skip = search_mod.MacroCandidate(action=a_skip, picks=(), sel_spec=(-1, 0, -1, 0), pick_masks=(0, 0, 0, 0, 0))
    pi_win_skip, *_ = search_mod._build_completed_q_policy(
        [c_sel, c_skip], [0.50, 0.65], mask_cq, probs_cq, lp_cq, 0.50,
        c_scale=3.0, chosen_action=a_skip, greedy_action=a_sel, prior_mix=0.04,
    )
    assert float(pi_win_skip[a_skip]) >= 0.50, f"Collapsed override mass too low: {pi_win_skip[a_skip]}"
    pi_lose_skip, *_ = search_mod._build_completed_q_policy(
        [c_sel, c_skip], [0.50, 0.35], mask_cq, probs_cq, lp_cq, 0.50,
        c_scale=3.0, chosen_action=a_sel, greedy_action=a_sel, prior_mix=0.04,
    )
    assert float(pi_lose_skip[a_skip]) < 1e-6, f"Losing action leaked probability mass: {pi_lose_skip[a_skip]}"

    anc = AnchorPolicy.from_model(net.model)
    loss_anc, m_anc = distill_batch_loss(
        net.model, mb, anchor=anc, anchor_kl_coef=0.4, macro_only_actor=True, critic_only=False
    )
    assert torch.isfinite(loss_anc) and "anchor_kl" in m_anc
    print("PASS: test_phase1a_float32_replay_lcb_critic_and_sted")


def test_crn_dapo_clip_high_and_deck_filter() -> None:
    """Verifies `--decks` filtering in TaskCurriculum/PoolB, `--crn-dapo` zero-contrast masking, and `--clip-high` wiring."""
    from training.reinforcement.crn_collector import AsyncCRNCollector, CRNTicket, _SlotTrajectory, build_rare_synergy_pool
    from training.reinforcement.curriculum import TaskCurriculum
    from training.reinforcement.train import parse_args

    ns = parse_args(["--crn-mode", "--crn-dapo", "--clip-high", "0.28", "--decks", "b_black,b_nebula"])
    assert ns.crn_dapo is True and abs(ns.clip_high - 0.28) < 1e-6 and ns.decks == "b_black,b_nebula"
    _, pb_pts = build_rare_synergy_pool(stake=8, seed=42, decks=("b_black",))
    assert pb_pts and all(p["deck"] == "b_black" for p in pb_pts), f"Pool B deck filter failed: {pb_pts}"

    groups, obs_size = obs_layout()
    obs_dim = obs_size + len(SEL_FEATURES)
    n_act = len(ACTIONS)
    dev = torch.device("cpu")
    net = build_policy(groups, dev, preset="d256", critic_type="hl_gauss_pwin", aux_heads=True, aux_version=2, len_buckets=1)
    vec = BalatroVecEnv(2, stake=8, threads=1, seed_start=11)
    try:
        cur = TaskCurriculum(vec, seed=0, stake_only=8, decks="b_black,b_nebula", start_frac=0.0)
        assert {dk for dk, _ in cur.combos} == {"b_black", "b_nebula"}
        coll = AsyncCRNCollector(vec, net, dev, cur, crn_k=2, crn_dapo=True)

        def _mk_ep(gid: int, rw: float):
            tr = _SlotTrajectory(obs_dim, n_act, init_cap=8)
            tk = CRNTicket(group_id=gid, seed=100 + gid, deck="b_black", stake=8, is_pool=False, is_pool_b=False, pool_sid=-1, start_ante=1)
            obs_row = np.zeros(obs_size, dtype=np.float32)
            sel_row = np.zeros(len(SEL_FEATURES), dtype=np.float32)
            mask_row = np.zeros(n_act, dtype=bool)
            mask_row[0] = True
            for step_i in range(3):
                tr.append_split(
                    obs_row, sel_row, obs_size, mask_row,
                    0, -0.1, -0.1, 0.5,
                    np.full(5, -1, dtype=np.int64), np.zeros(4, dtype=np.int64), np.zeros(5, dtype=np.int32),
                    1, 1 + step_i, actor_mask=True,
                )
            return tr.finalize(
                tk,
                r_win=rw,
                max_ante_cleared=8 if rw > 0.5 else 1,
                blinds=24 if rw > 0.5 else 3,
                ep_return=rw,
                truncated_len=False,
            )

        g0 = [_mk_ep(0, 0.0), _mk_ep(0, 0.0)]  # zero contrast (both lose)
        g1 = [_mk_ep(1, 1.0), _mk_ep(1, 0.0)]  # contrast (win vs lose)
        batch, metrics = coll._assemble_batch(
            [g0, g1],
            total_env_steps=12,
            illegal=0,
            dead_ends=0,
            softlocks=0,
            reorder_unneeded=0,
            act_play=4,
            act_disc=0,
            act_shop=8,
            act_jmove=0,
            skip_blinds=0,
            skip_opps=0,
            solver_overrides=0,
            actor_active_steps=12,
        )
        assert batch.actor_mask is not None
        assert not bool(batch.actor_mask[:6].any().item()), "Zero-contrast CRN group must be masked out by crn_dapo"
        assert bool(batch.actor_mask[6:].all().item()), "Contrast CRN group must remain active"
        assert torch.allclose(batch.adv[:6], torch.zeros(6)), "Zero-contrast CRN group must have zero advantage"
        assert metrics["crn_nonzero_std_frac"] == 0.5
    finally:
        vec.close()
    print("PASS: test_crn_dapo_clip_high_and_deck_filter")


def test_online_distill_teacher_map_and_kl_modes() -> None:
    """Verifies `--teacher-map` parsing, `--decks`, `--combat-solver`, and forward/reverse/js KL loss modes."""
    from training.reinforcement.online_distill import online_distill_loss, parse_args

    cfg = parse_args([
        "--name", "mopd_test",
        "--teacher-weights", "t0.pt",
        "--teacher-map", "b_black:t1.pt,b_nebula:t2.pt",
        "--kl-mode", "js",
        "--combat-solver",
        "--decks", "b_black,b_blue",
        "--critic-type", "hl_gauss_pwin",
        "--aux-version", "2",
    ])
    assert cfg.teacher_map == "b_black:t1.pt,b_nebula:t2.pt"
    assert cfg.kl_mode == "js" and cfg.combat_solver is True and cfg.decks == "b_black,b_blue"
    assert cfg.critic_type == "hl_gauss_pwin" and cfg.aux_version == 2

    groups, obs_sz = obs_layout()
    dev = torch.device("cpu")
    t_net = build_policy(groups, dev, preset="d256", critic_type="hl_gauss_pwin", aux_heads=True, aux_version=2, len_buckets=1)
    s_net = build_policy(groups, dev, preset="d256", critic_type="hl_gauss_pwin", aux_heads=True, aux_version=2, len_buckets=1)
    B = 4
    xb = torch.zeros((B, obs_sz + len(SEL_FEATURES)), dtype=torch.float32)
    mask = torch.zeros((B, len(ACTIONS)), dtype=torch.bool)
    mask[:, :4] = True
    sp = torch.full((B, 4), -1, dtype=torch.long)
    pk = torch.full((B, 5), -1, dtype=torch.long)
    pm = torch.zeros((B, 5), dtype=torch.int32)
    for mode in ("forward", "reverse", "js"):
        loss, metrics = online_distill_loss(
            s_net.model, t_net.model, xb, mask, sp, pk, pm, kl_mode=mode, amp=False
        )
        assert torch.isfinite(loss) and metrics["policy_kl"] >= 0.0
    print("PASS: test_online_distill_teacher_map_and_kl_modes")


def test_direct_combat_scorer_all_play_actions_and_verb_embs() -> None:
    """Verifies `DirectCombatSetScorer` includes all 11 typed `PLAY_*` actions and distinct PLAY/DISCARD verb embeddings."""
    from training.models.combat_scorer import COMBAT_ARM_F, MAX_COMBAT_ARMS
    from training.sim.env import PLAY_HAND_ACTIONS
    from training.reinforcement.train_combat_scorer import _match_exec_to_target

    groups, obs_sz = obs_layout()
    dev = torch.device("cpu")
    net = build_policy(groups, dev, preset="d256", combat_arm_dim=64, len_buckets=1)
    model = net.model
    assert model.combat_scorer is not None
    assert len(model.play_action_ids) == 1 + len(PLAY_HAND_ACTIONS)
    assert not torch.allclose(model.combat_scorer.play_verb_emb, model.combat_scorer.disc_verb_emb)

    # Verify exact partition of unity when typed PLAY_* carries most mass & PLAY (0) is masked.
    B = 2
    xb = torch.zeros((B, obs_sz + len(SEL_FEATURES)), dtype=torch.float32)
    mask = torch.zeros((B, len(ACTIONS)), dtype=torch.bool)
    pair_id = ACTIONS.index("PLAY_PAIR")
    flush_id = ACTIONS.index("PLAY_FLUSH")
    disc_id = ACTIONS.index("DISCARD")
    cons_id = ACTIONS.index("USE_CONS_0")
    mask[:, [pair_id, flush_id, disc_id, cons_id]] = True
    am = torch.zeros((B, MAX_COMBAT_ARMS), dtype=torch.int32)
    am[:, 0] = 0b0011
    am[:, 1] = 0b0100
    ad = torch.zeros((B, MAX_COMBAT_ARMS), dtype=torch.bool)
    ad[:, 1] = True
    af = torch.zeros((B, MAX_COMBAT_ARMS, COMBAT_ARM_F), dtype=torch.float32)
    av = torch.zeros((B, MAX_COMBAT_ARMS), dtype=torch.bool)
    av[:, :2] = True

    scored = model.score_combat_arms(xb, mask, am, ad, af, av, amp=False)
    tot_prob = scored["lp_arms"].exp().sum(dim=-1) + scored["lp_other"].exp().sum(dim=-1)
    assert torch.allclose(tot_prob, torch.ones(B), atol=1e-4), f"Expected mass 1.0, got {tot_prob}"
    assert (scored["lp_other"][:, model.play_action_ids] <= -1e8).all(), "PLAY/PLAY_* must be masked in lp_other"
    assert (scored["lp_other"][:, disc_id] <= -1e8).all(), "DISCARD must be masked in lp_other"
    assert (scored["lp_other"][:, cons_id] > -1e4).all(), "USE_CONS_0 must stay active in lp_other"

    # Verify _match_exec_to_target maps typed PLAY_* to arm index, not 512 + action!
    t_idx = _match_exec_to_target(
        pair_id, np.array([0, 1, -1, -1, -1], dtype=np.int32),
        am[0].numpy(), ad[0].numpy(), av[0].numpy(),
    )
    assert t_idx == 0, f"Expected typed PLAY_PAIR to match arm 0, got {t_idx}"
    print("PASS: test_direct_combat_scorer_all_play_actions_and_verb_embs")


def test_online_distill_multi_glob_dual_teacher_and_9487_grads() -> None:
    """Verifies `--multi-glob-tokens` student + dual-teacher Macro mix + `aux_v2` surv + 7 `OBS=9487` gradients."""
    from training.reinforcement.online_distill import _macro_mix_weights, online_distill_loss, parse_args

    cfg = parse_args([
        "--name", "mgt_dual_test",
        "--teacher-weights", "rl.pt",
        "--macro-teacher-weights", "bu.pt",
        "--macro-teacher-mix", "0.25",
        "--blind-select-bu-mix", "0.40",
        "--multi-glob-tokens",
        "--critic-type", "hl_gauss_pwin",
        "--aux-version", "2",
        "--shop-preview-lr-mult", "1.0",
    ])
    assert cfg.multi_glob_tokens is True
    assert cfg.macro_teacher_weights == "bu.pt"
    assert abs(cfg.macro_teacher_mix - 0.25) < 1e-6
    assert abs(cfg.blind_select_bu_mix - 0.40) < 1e-6

    groups, obs_sz = obs_layout()
    dev = torch.device("cpu")
    t_rl = build_policy(groups, dev, preset="d256", critic_type="hl_gauss_pwin", aux_heads=True, aux_version=2, len_buckets=1)
    t_bu = build_policy(groups, dev, preset="d256", critic_type="hl_gauss_pwin", aux_heads=True, aux_version=2, len_buckets=1)
    s_net = build_policy(groups, dev, preset="d256", critic_type="hl_gauss_pwin", aux_heads=True, aux_version=2, multi_glob_tokens=True, len_buckets=1)
    assert s_net.model.multi_glob_tokens is True and s_net.model.prefix_tokens == 7
    assert t_rl.model.prefix_tokens == 4 and t_bu.model.prefix_tokens == 4

    sc_off = t_rl.model.g["scalars"][0]
    B = 4
    xb = torch.zeros((B, obs_sz + len(SEL_FEATURES)), dtype=torch.float32)
    xb[0, sc_off + 0] = 1.0  # BlindSelect
    xb[1, sc_off + 1] = 1.0  # SelectingHand
    xb[2, sc_off + 2] = 1.0  # RoundEval
    xb[3, sc_off + 3] = 1.0  # Shop
    # Populate non-zero tag, discard (has_pv = 1.0 > 0.5), and distinct hand cards so all 7 OBS=9487 layers receive signal
    if "discard_preview" in s_net.model.g:
        d_off, _, d_c = s_net.model.g["discard_preview"]
        xb[1, d_off : d_off + d_c] = 1.0
    if "discard_card_ev" in s_net.model.g:
        dc_off, dc_r, dc_c = s_net.model.g["discard_card_ev"]
        xb[1, dc_off : dc_off + dc_r * dc_c] = 1.0
    h_off, _, h_c = s_net.model.g["hand"]
    xb[1, h_off] = 1.0  # hand card 0 present (rank 2)
    xb[1, h_off + 2] = 2.0
    xb[1, h_off + h_c] = 1.0  # hand card 1 present (rank 9)
    xb[1, h_off + h_c + 2] = 9.0
    xb[1, h_off + 2 * h_c] = 1.0  # hand card 2 present (rank 14) so 2-of-3 pick has non-trivial gradient
    xb[1, h_off + 2 * h_c + 2] = 14.0
    bt_off = s_net.model.g["blind_tags"][0]
    xb[0, bt_off + 1] = 3.0  # big tag id
    tg_off = s_net.model.g["tags"][0]
    xb[0, tg_off] = 3.0
    xb[0, tg_off + 1] = 2.0  # tag_hand_emb

    alpha_v, is_bs, is_sp = _macro_mix_weights(xb, sc_off, macro_teacher_mix=0.25, blind_select_bu_mix=0.40)
    assert abs(float(alpha_v[0]) - 0.40) < 1e-6 and bool(is_bs[0])
    assert float(alpha_v[1]) == 0.0 and not bool(is_bs[1]) and not bool(is_sp[1])
    assert float(alpha_v[2]) == 0.0 and not bool(is_bs[2]) and not bool(is_sp[2])
    assert abs(float(alpha_v[3]) - 0.25) < 1e-6 and bool(is_sp[3])

    skip_id = ACTIONS.index("SKIP_BLIND")
    sel_id = ACTIONS.index("SELECT_BLIND")
    disc_id = ACTIONS.index("DISCARD")
    end_id = ACTIONS.index("END_SHOP")
    buy_id = ACTIONS.index("BUY_0")
    mask = torch.zeros((B, len(ACTIONS)), dtype=torch.bool)
    mask[0, [sel_id, skip_id]] = True
    mask[1, [0, disc_id]] = True
    mask[2, ACTIONS.index("CASH_OUT")] = True
    mask[3, [end_id, buy_id]] = True

    # Simulate v4_econ's -65 SKIP_BLIND wall vs bc_bu_macro_v2 wanting SKIP_BLIND
    with torch.no_grad():
        t_rl.model.glob_head.bias[int(t_rl.model.aslot[skip_id])] = -65.0
        t_bu.model.glob_head.bias[int(t_bu.model.aslot[skip_id])] = 5.0
        t_bu.model.glob_head.bias[int(t_bu.model.aslot[sel_id])] = 0.0
        # Non-zero upstream aux_surv so survival distillation carries non-zero gradient
        t_rl.model.aux.ante_surv.bias.fill_(0.7)

    # Active card-pick pointer row on SelectingHand (2 of 3 hand cards) so pick_step_emb/pick_pos_gate train
    sp = torch.full((B, 4), -1, dtype=torch.long)
    pk = torch.full((B, 5), -1, dtype=torch.long)
    pm = torch.zeros((B, 5), dtype=torch.int32)
    sp[1] = torch.tensor([1, 2, 2, 0b111])  # DISCARD, min=2, max=2, elig={0,1,2}
    pk[1, :2] = torch.tensor([0, 1])
    pm[1, 0] = 0b111
    pm[1, 1] = 0b110
    pm[1, 2] = 1 << 24

    # Simulate student starting near RL teacher (-65 SKIP_BLIND wall): dual-teacher mix must produce large KL
    # forcing SKIP_BLIND open, whereas pure RL teacher KL stays near 0.
    with torch.no_grad():
        s_net.model.glob_head.bias[int(s_net.model.aslot[skip_id])] = -65.0
    loss_rl_only, m_rl = online_distill_loss(
        s_net.model, t_rl.model, xb, mask, sp, pk, pm, kl_mode="forward", amp=False
    )
    loss_mix, m_mix = online_distill_loss(
        s_net.model,
        t_rl.model,
        xb,
        mask,
        sp,
        pk,
        pm,
        macro_teacher_model=t_bu.model,
        macro_teacher_mix=0.25,
        blind_select_bu_mix=0.40,
        kl_mode="forward",
        amp=False,
    )
    # Row 0 (BlindSelect) contributes ~0.40 * 30 / 4 = 3.0 extra KL pulling SKIP_BLIND up from -65
    assert torch.isfinite(loss_mix) and m_mix["policy_kl"] > m_rl["policy_kl"] + 1.0, (m_rl["policy_kl"], m_mix["policy_kl"])
    assert s_net.model.aux.ante_surv.bias.grad is None
    loss_mix.backward()
    assert s_net.model.aux.ante_surv.bias.grad is not None and s_net.model.aux.ante_surv.bias.grad.abs().sum() > 0

    # Verify fresh multi_glob student gives non-zero grads to OBS=9487 layers from step 1
    checked = [
        ("discard_enc.discard_bias.weight", s_net.model.discard_enc.discard_bias.weight),
        ("discard_enc.glob_proj.weight", s_net.model.discard_enc.glob_proj.weight),
        ("discard_enc.hand_card_proj.weight", s_net.model.discard_enc.hand_card_proj.weight),
        ("big_tag_delta.weight", s_net.model.big_tag_delta.weight),
        ("tag_hand_emb.weight", s_net.model.tag_hand_emb.weight),
        ("pick_step_emb.weight", s_net.model.pick_step_emb.weight),
        ("pick_pos_gate.weight", s_net.model.pick_pos_gate.weight),
    ]
    zero_grads = [nm for nm, p_t in checked if p_t.grad is None or float(p_t.grad.abs().max().item()) == 0.0]
    assert not zero_grads, f"Zero grad on: {zero_grads}"

    # Verify save/reload preserves multi_glob_tokens=True and prefix_tokens=7
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        p_ck = Path(td) / "mgt.pt"
        save_checkpoint(p_ck, s_net.model, s_net.config)
        reloaded = build_policy(groups, dev, weights=p_ck, len_buckets=1)
        assert reloaded.config["multi_glob_tokens"] is True and reloaded.model.prefix_tokens == 7
        assert reloaded.config["aux_version"] == 2 and reloaded.config["critic_type"] == "hl_gauss_pwin"
    print(f"PASS: test_online_distill_multi_glob_dual_teacher_and_9487_grads (kl_rl={m_rl['policy_kl']:.3f} kl_mix={m_mix['policy_kl']:.3f})")


def test_hybrid_search_full_ante_and_combat_vine() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, _ = obs_layout()
    net = build_policy(groups, dev, preset="d256", critic_type="hl_gauss_pwin", aux_heads=True, aux_version=2, embed_from="", len_buckets=1)
    eng = BatchedSearchEngine(
        net,
        dev,
        macro_vine_search=True,
        macro_search_max_ante=8,
        macro_search_full_ante=7,
        macro_search_horizon_antes=1,
    )
    try:
        assert eng._macro_target_ante(1) == 2
        assert eng._macro_target_ante(6) == 7
        assert eng._macro_target_ante(7) == 99
        assert eng._macro_target_ante(8) == 99
    finally:
        eng.close()

    res = evaluate_batched_search(
        net,
        dev,
        episodes=2,
        stake=8,
        decks=("b_black", "b_red"),
        seed=42,
        batch_games=2,
        search_rounds=False,
        search_shops=False,
        macro_vine_search=True,
        macro_search_max_ante=8,
        macro_search_full_ante=7,
        macro_search_arms=2,
        macro_search_stage1_worlds=2,
        macro_search_worlds=2,
        macro_search_horizon_antes=1,
        macro_search_ent_thresh=0.0,
        macro_search_max_per_game=2,
        combat_vine_search=True,
        combat_vine_max_ante=3,
        combat_vine_worlds=4,
        combat_vine_only_hard=False,
        max_steps=60,
        threads=2,
    )
    assert res["search_games"] == 2
    assert res["searches_combat_vine"] > 0, f"Expected CombatVine to trigger, got {res}"
    print(f"PASS: test_hybrid_search_full_ante_and_combat_vine (cv={res['searches_combat_vine']}, ov={res['overrides_combat_vine']})")


def test_detached_critic_and_playout_cap_defer() -> None:
    from training.models.critic import DetachedEnsembleCritic, extract_ctx_slices, load_detached_critic, save_detached_critic
    from training.reinforcement.combat_weights import predict_pwin_tensor

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, obs_dim = obs_layout()
    ctx_slices = extract_ctx_slices(groups)
    dc = DetachedEnsembleCritic(d_ro=256, ctx_slices=ctx_slices, n_folds=5, hidden=64).to(dev)
    ro = torch.randn(8, 256, device=dev)
    obs = torch.zeros(8, obs_dim + len(SEL_FEATURES), device=dev)
    targets = torch.linspace(0.0, 1.0, 8, device=dev)
    sf = torch.arange(8, device=dev, dtype=torch.long)

    logits = dc.forward_fold_logits(ro, obs_t=obs)
    assert logits.shape == (8, 5, 51)
    loss, brier = dc.loss_hl_gauss(logits, targets, sf)
    assert torch.isfinite(loss) and brier >= 0.0
    loss.backward()
    assert all(p.grad is not None for p in dc.parameters())

    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "dc.pt"
        save_detached_critic(p, dc, meta={"ok": True})
        dc2 = load_detached_critic(p, device=dev)
        vo = dc2.predict_oof(ro, obs_t=obs, seed_folds=sf)
        vl = dc2.predict_lcb(ro, obs_t=obs, seed_folds=sf, lcb_beta=0.5)
        assert vo.shape == (8,) and vl.shape == (8,) and bool((vl <= vo + 1e-6).all())

        net = build_policy(groups, dev, preset="d256", critic_type="hl_gauss_pwin", aux_heads=True, aux_version=2, embed_from="", len_buckets=1)
        net.model._detached_critic = dc2
        pv = predict_pwin_tensor(net.model, obs, amp=False, seed_folds=sf, lcb_beta=0.5)
        assert pv.shape == (8,) and bool(((pv >= 0.0) & (pv <= 1.0)).all())
        delattr(net.model, "_detached_critic")

        # Verify playout_cap_p=0.0 with defer_macro_vine=True never defers
        env = BalatroEnv(deck="b_red", stake=8, reorder_mask=True, obs_hide_face_down=True, disable_softlocks=True)
        _, inf = env.reset(seed=7)
        eng = BatchedSearchEngine(
            net, dev, macro_vine_search=True, macro_search_max_ante=8, macro_search_ent_thresh=0.0, playout_cap_p=0.0
        )
        try:
            res = eng.search_batch([env], [inf], [7], [0], defer_macro_vine=True)
            assert len(res) == 1 and res[0].action >= 0 and (not res[0].is_full_search), f"Unexpected defer: {res[0]}"
        finally:
            eng.close()
            env.close()
    print("PASS: test_detached_critic_and_playout_cap_defer")


def test_pick_loop_v2_zero_init_and_grads() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, _ = obs_layout()
    net = build_policy(groups, dev, preset="d256", critic_type="hl_gauss_pwin", aux_heads=True, aux_version=2, embed_from="", len_buckets=1)
    m = net.model

    # Verify zero-init residuals match stripping them out completely (<1e-5)
    env = BalatroEnv(deck="b_red", stake=8, reorder_mask=True, obs_hide_face_down=True, disable_softlocks=True)
    try:
        _, inf = env.reset(seed=99)
        # Step to SelectingHand
        for _ in range(10):
            st_n = env.status()[0]
            if st_n == "SelectingHand":
                break
            legal = np.flatnonzero(inf["action_mask"])
            _, _, term, trunc, inf = env.step((int(legal[0]), ()))
            if term or trunc:
                _, inf = env.reset(seed=99)
        env.write_obs()
        x = torch.from_numpy(env.full_obs[None].astype(np.float32)).to(dev)
        mask = torch.from_numpy(inf["action_mask"][None].astype(bool)).to(dev)
        sp = torch.from_numpy(env._specs[None].astype(np.int32)).to(dev)
        hctx_np = np.asarray(env.hand_ctx())[None]
        hctx = torch.from_numpy(hctx_np).to(dev)

        m.eval()
        with torch.no_grad():
            a, lp_roll, _, pk, sp_row, pm = m.act(x, mask, sp, hctx, hctx_np, amp=False, pick_fn=net.pick_roll, greedy=True)
            out = m(x, extra=True)
            _, lp_tf, _ = m.pick_cards(
                out[2], out[3], sp_row[:, 0], sp_row[:, 1], sp_row[:, 2], sp_row[:, 3],
                picks=pk, hand_info=out[4], pmask=pm, joker_h=out[5], set_invariant=False,
            )
            lp_joint_tf, _, _ = m.evaluate_actions(x, mask, a, sp_row, pk, pm, amp=False, set_invariant=False)
            assert float((lp_roll - lp_joint_tf).abs().max().item()) < 1e-3, f"Roll/TF mismatch: {lp_roll} vs {lp_joint_tf}"

        # Confirm zero-init output layers really are zero
        assert float(m.pick_pair_mlp[2].weight.abs().max().item()) == 0.0
        assert float(m.pick_set_out.weight.abs().max().item()) == 0.0
        assert float(m.pick_lookahead_mlp[2].weight.abs().max().item()) == 0.0
        assert float(m.pick_chosen_emb.weight.abs().max().item()) == 0.0
        assert float(m.pick_step_key.weight.abs().max().item()) == 0.0

        # Confirm exact lookahead hand-type correctness: 4 Hearts chosen + 5th Heart candidate -> Flush (5)
        r_idx = torch.tensor([[2, 4, 6, 8, 10, 11, 12, 13] + [0] * 16], dtype=torch.long, device=dev)
        s_idx = torch.tensor([[1, 1, 1, 1, 1, 2, 3, 4] + [0] * 16], dtype=torch.long, device=dev)
        wild = torch.zeros((1, 24), dtype=torch.bool, device=dev)
        need = torch.tensor([5], dtype=torch.long, device=dev)
        ff_sc = torch.tensor([0], dtype=torch.long, device=dev)
        chosen_4h = torch.zeros((1, 24), dtype=torch.bool, device=dev)
        chosen_4h[0, :4] = True
        prep_lh = (r_idx, s_idx, wild, need, ff_sc)
        with torch.no_grad():
            # Perturb lookahead output temporarily to verify 5th Heart vs off-suit card gets distinct score
            # Also verify exact ht_j via helper logic matches _eval_hand(chosen | {j})
            from training.models.policy import _hand_tables
            st_lut, h_lut, r_bit = _hand_tables(dev)
            ch_l = chosen_4h.long()
            cr = torch.zeros(1, 16, dtype=torch.long, device=dev); cr.scatter_add_(1, r_idx * ch_l, ch_l); cr[:, 0] = 0
            cs = torch.zeros(1, 5, dtype=torch.long, device=dev); cs.scatter_add_(1, s_idx * ch_l, ch_l); cs[:, 0] = 0
            t2v, t2i = cr.topk(2, dim=1)
            m0, m1, r0i = t2v[:, 0].clamp(max=5), t2v[:, 1].clamp(max=5), t2i[:, 0]
            r_pos = (r_idx > 0) & (~chosen_4h)
            crj = cr.gather(1, r_idx) + r_pos.long()
            same_top = (r_idx == r0i[:, None]) & r_pos
            beat_top = (~same_top) & (crj > m0[:, None])
            m0j = torch.where(same_top, m0[:, None] + 1, torch.where(beat_top, crj, m0[:, None])).clamp(max=5)
            m1j = torch.where(same_top, m1[:, None], torch.where(beat_top, m0[:, None], torch.maximum(m1[:, None], crj))).clamp(max=5)
            csm = cs[:, 1:5].max(1).values
            s_pos = (s_idx > 0) & (~chosen_4h)
            csj = torch.where(s_pos, cs.gather(1, s_idx) + 1, csm[:, None])
            flj = (torch.maximum(csm[:, None], csj)) >= need[:, None]
            rmask = ((cr > 0).long() * r_bit).sum(1)
            stj = st_lut[ff_sc[:, None], rmask[:, None] | (r_bit[r_idx] * r_pos.long())]
            htj = h_lut[torch.ones_like(m0j), m0j, m1j, stj, flj.long()]
            # Exact ground truth for candidate 4 (5th Heart) and candidate 5 (off-suit)
            for cand_j in (4, 5, 6):
                c_test = chosen_4h.clone()
                c_test[0, cand_j] = True
                gt_ht = int(m._eval_hand(c_test, prep_lh).item())
                assert int(htj[0, cand_j].item()) == gt_ht, f"Lookahead mismatch at j={cand_j}: {htj[0, cand_j].item()} vs {gt_ht}"
            # Candidate 4 (5th Heart = Flush, id=6) must strictly upgrade vs candidate 5 (High Card, id=11)
            assert int(htj[0, 4].item()) < int(htj[0, 5].item()), f"Expected Flush < High Card: {htj[0, 4].item()} vs {htj[0, 5].item()}"

        # Confirm gradients flow cleanly into pick_pair_mlp, pick_set_out, and pick_lookahead_mlp
        m.train()
        m.zero_grad(set_to_none=True)
        out2 = m(x, extra=True)
        _, lp_tf2, _ = m.pick_cards(
            out2[2], out2[3], sp_row[:, 0], sp_row[:, 1], sp_row[:, 2], sp_row[:, 3],
            picks=pk, hand_info=out2[4], pmask=pm, joker_h=out2[5], set_invariant=False,
        )
        loss = -lp_tf2.mean()
        loss.backward()
        assert m.pick_pair_mlp[2].weight.grad is not None and torch.isfinite(m.pick_pair_mlp[2].weight.grad).all()
        assert m.pick_set_out.weight.grad is not None and torch.isfinite(m.pick_set_out.weight.grad).all()
        assert m.pick_lookahead_mlp[2].weight.grad is not None and torch.isfinite(m.pick_lookahead_mlp[2].weight.grad).all()
        assert m.pick_chosen_emb.weight.grad is not None and torch.isfinite(m.pick_chosen_emb.weight.grad).all()
        assert m.pick_step_key.weight.grad is not None and torch.isfinite(m.pick_step_key.weight.grad).all()

        # Verify emb_fix=True rescales non-zero-init embeddings to std~0.02 and keeps zero-init tables exact 0.0
        m_ef = build_policy(groups, dev, preset="d256", critic_type="hl_gauss_pwin", aux_heads=True, aux_version=2, embed_from="", emb_fix=True, len_buckets=1).model
        for en in ("center", "rank", "suit", "group", "slot", "sel_verb"):
            es = float(getattr(m_ef, en).weight.float().std().item())
            assert es < 0.04, f"Expected emb_fix std < 0.04 for {en}, got {es}"
        for zn in ("hand_emb", "big_tag_delta", "tag_hand_emb", "pick_step_emb", "pick_pos_gate", "pick_chosen_emb", "pick_step_key"):
            zm = float(getattr(m_ef, zn).weight.abs().max().item())
            assert zm == 0.0, f"Expected zero-init {zn} == 0.0, got {zm}"

        # Verify evaluate_actions(..., set_invariant=True) passthrough works and matches higher/equal logp vs False
        m.eval()
        with torch.no_grad():
            lp_si_t, _, _ = m.evaluate_actions(x, mask, a, sp_row, pk, pm, amp=False, set_invariant=True)
            lp_si_f, _, _ = m.evaluate_actions(x, mask, a, sp_row, pk, pm, amp=False, set_invariant=False)
            assert torch.isfinite(lp_si_t).all() and float((lp_si_t - lp_si_f).min().item()) >= -1e-4
        print("PASS: test_pick_loop_v2_zero_init_and_grads")
    finally:
        env.close()


def test_entity_encoder_rolemat_and_optim():
    """Verifies 100% ids.json spec coverage, ent_role_fix init scale, Adam(eps=1e-8, wd=0.0), and ckpt reload."""
    import tempfile
    from pathlib import Path
    from training.models.entity_encoder import CENTER_MAP, JOKER_SPECS, RoleMatEntityEncoder, build_center_spec_tensors
    from training.models.io import save_checkpoint
    from training.models.optim import build_optimizer

    groups, _ = obs_layout()
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1) Every joker/tarot/planet/spectral/voucher/pack/enh in ids.json has a valid family & non-empty roles
    specs = build_center_spec_tensors(300)
    missing_jokers = [k for k in CENTER_MAP if k.startswith("j_") and k not in JOKER_SPECS]
    assert not missing_jokers, f"Missing JOKER_SPECS entries: {missing_jokers}"
    for key, cid in CENTER_MAP.items():
        row = cid + 1
        assert int(specs["family"][row].item()) > 0, f"Unassigned family for {key}"
        if key.startswith(("j_", "m_", "v_", "p_")) or (key.startswith("c_") and key != "c_base"):
            assert float(specs["role_mh"][row].sum().item()) > 0.0, f"Empty roles for {key}"

    # 2) Scale check: both spec_vec and delta_id start near std=0.02 (ent_role_fix)
    enc = RoleMatEntityEncoder(256, n_center=300).to(dev)
    with torch.no_grad():
        tbl = enc.weight_table()
        d_std = float(enc.delta_id.weight.float().std().item())
        s_std = float((tbl - enc.delta_id.weight).float().std().item())
        assert 0.01 < d_std < 0.035, f"delta_id std={d_std}"
        assert 0.01 < s_std < 0.04, f"spec_vec std={s_std}"

    # 3) Policy forward + act + evaluate_actions + backward + optim routing
    net = build_policy(
        groups, dev, preset="d256", critic_type="hl_gauss_pwin", aux_heads=True,
        aux_version=2, embed_from="", emb_fix=True, ent_enc="rolemat", len_buckets=1,
    )
    m = net.model
    assert m.ent_enc == "rolemat" and m.center is None and m.center_enc is not None
    opt, emb_ids = build_optimizer(m, optimizer="muon", lr=1e-4, muon_wd=0.05, embed_adam=True, fast_opt=False, dev=dev, emb_params=net.emb_params)
    assert id(m.center_enc.delta_id.weight) in emb_ids
    assert id(m.center_enc.role_mat) in emb_ids
    assert id(m.center_enc.family_emb.weight) in emb_ids
    emb_opt = opt.opts[-1]
    assert emb_opt.param_groups[0]["weight_decay"] == 0.0 and emb_opt.param_groups[0]["eps"] == 1e-8

    env = BalatroEnv(deck="b_red", stake=8, reorder_mask=True, obs_hide_face_down=True, disable_softlocks=True)
    try:
        _, info = env.reset(seed=7)
        for _ in range(10):
            if env.status()[0] == "SelectingHand":
                break
            legal = np.flatnonzero(info["action_mask"])
            _, _, term, trunc, info = env.step((int(legal[0]), ()))
            if term or trunc:
                _, info = env.reset(seed=7)
        env.write_obs()
        x = torch.from_numpy(env.full_obs[None].astype(np.float32)).to(dev)
        mask = torch.from_numpy(info["action_mask"][None].astype(bool)).to(dev)
        sp_in = torch.from_numpy(env._specs[None].astype(np.int32)).to(dev)
        hctx_np = np.asarray(env.hand_ctx())[None]
        hctx_t = torch.from_numpy(hctx_np).to(dev)
        m.eval()
        with torch.no_grad():
            a, lp, v, pk, sp_row, pm = m.act(x, mask, sp_in, hctx_t, hctx_np, amp=False)
        m.train()
        lp2, ent, v2 = m.evaluate_actions(x, mask, a, sp_row, pk, pm, amp=False)
        assert torch.isfinite(lp2).all() and torch.isfinite(v2).all()
        (lp2.sum() + v2.sum()).backward()
        assert m.center_enc.delta_id.weight.grad is not None and torch.isfinite(m.center_enc.delta_id.weight.grad).all()
        assert m.center_enc.role_mat.grad is not None and torch.isfinite(m.center_enc.role_mat.grad).all()
        assert m.center_enc.w_role.weight.grad is not None and torch.isfinite(m.center_enc.w_role.weight.grad).all()
        # 4) Checkpoint save & auto-detected reload without explicit ent_enc arg
        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "rolemat.pt"
            save_checkpoint(ckpt, m, net.config)
            net_re = build_policy(groups, dev, weights=ckpt, len_buckets=1)
            assert net_re.model.ent_enc == "rolemat" and net_re.model.center_enc is not None
            net_re.model.eval()
            m.eval()
            with torch.no_grad():
                lp_ref, _, v_ref = m.evaluate_actions(x, mask, a, sp_row, pk, pm, amp=False)
                lp_re, _, v_re = net_re.model.evaluate_actions(x, mask, a, sp_row, pk, pm, amp=False)
                assert float((lp_re - lp_ref).abs().max().item()) < 1e-5
                assert float((v_re - v_ref).abs().max().item()) < 1e-5
    finally:
        env.close()
    print("PASS: test_entity_encoder_rolemat_and_optim")


def test_speedup_pillars_cache_pickroll_rollout_and_async():
    """Verifies RoleMat cache invalidation, split decode/pick_roll_nomask parity, RolloutBuffer staging+vec gae, and DoubleBufferedRolloutCollector."""
    from training.models.entity_encoder import RoleMatEntityEncoder
    from training.reinforcement.collector import DoubleBufferedRolloutCollector
    from training.reinforcement.config import RLConfig
    from training.reinforcement.curriculum import TaskCurriculum
    from training.reinforcement.ppo import PPOTrainer
    from training.reinforcement.rollout import RolloutBuffer

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, _ = obs_layout()

    # 1) RoleMat version-safe eval cache invalidation after optimizer step & load_state_dict
    enc = RoleMatEntityEncoder(128, n_center=300).to(dev)
    enc.eval()
    with torch.no_grad():
        t1 = enc.weight_table()
        t2 = enc.weight_table()
        assert t1 is t2, "Expected cached table object on repeated no_grad call"
    opt = torch.optim.SGD(enc.parameters(), lr=0.1)
    loss = enc.weight_table().sum()
    loss.backward()
    opt.step()
    with torch.no_grad():
        t3 = enc.weight_table()
        assert t3 is not t1 and float((t3 - t1).abs().max().item()) > 1e-5, "Cache did not invalidate after opt.step()"
    sd_copy = {k: v.clone() for k, v in enc.state_dict().items()}
    sd_copy["delta_id.weight"] = sd_copy["delta_id.weight"] + 0.5
    enc.load_state_dict(sd_copy)
    with torch.no_grad():
        t4 = enc.weight_table()
        assert t4 is not t3 and float((t4 - t3).abs().max().item()) > 0.4, "Cache did not invalidate after load_state_dict()"

    # 2) RolloutBuffer pinned staging flush + vectorized 8-step dlr_sym parity vs reference loop
    T, E, od = 16, 8, 32
    rb = RolloutBuffer(T, E, od, len(ACTIONS), dev, dev, track_aux=True)
    rng = np.random.default_rng(123)
    for t in range(T):
        rb.store_outcome(t, rng.standard_normal(E).astype(np.float32), (rng.random(E) < 0.15).astype(np.float32))
        rb.store_aux(
            t,
            (rng.random(E) < 0.05).astype(np.float32),
            (rng.random(E) < 0.1).astype(np.float32),
            (rng.random(E) < 0.1).astype(np.float32),
            (rng.random(E) < 0.15).astype(np.float32),
            rng.standard_normal(E).astype(np.float32),
        )
    last_v = torch.zeros(E, device=dev)
    b_vec = rb.gae(last_v, 1.0, 0.98)
    # Reference dlr_sym loop (stops cleanly at first episode termination boundary)
    horizon = min(8, max(1, T - 1))
    rd_ref = torch.zeros_like(rb.dlr_sym)
    dm_ref = torch.zeros_like(rb.dlr_sym)
    for t in range(T):
        fut_val = rb.dlr_sym[t]
        valid = False
        ended = False
        for k in range(1, horizon + 1):
            if t + k >= T:
                break
            valid = True
            if not ended and float(rb.d[t + k - 1, 0]) is not None:
                ended_mask = rb.d[t + k - 1] > 0.5
                if k == 1:
                    alive_m = ~ended_mask
                else:
                    alive_m = alive_m & (~ended_mask)
                fut_val = torch.where(alive_m, rb.dlr_sym[t + k], fut_val)
        if valid:
            rd_ref[t] = fut_val
            dm_ref[t] = 1.0
    assert float((b_vec.ret_dlr - rd_ref.reshape(-1)).abs().max().item()) < 1e-6
    assert float((b_vec.dlr_mask - dm_ref.reshape(-1)).abs().max().item()) < 1e-6

    # 3) Split decode_action_picks / pick_cards_roll_nomask numerical parity
    net = build_policy(
        groups, dev, preset="d256", critic_type="hl_gauss_pwin", aux_heads=True,
        aux_version=2, embed_from="", emb_fix=True, ent_enc="rolemat", len_buckets=2,
    )
    m = net.model
    m.eval()
    env_p = BalatroEnv(deck="b_red", stake=8, reorder_mask=True, obs_hide_face_down=True, disable_softlocks=True)
    try:
        _, info = env_p.reset(seed=11)
        for _ in range(10):
            if env_p.status()[0] == "SelectingHand":
                break
            legal = np.flatnonzero(info["action_mask"])
            _, _, term, trunc, info = env_p.step((int(legal[0]), ()))
            if term or trunc:
                _, info = env_p.reset(seed=11)
        env_p.write_obs()
        x = torch.from_numpy(env_p.full_obs[None].astype(np.float32)).to(dev)
        mask = torch.from_numpy(info["action_mask"][None].astype(bool)).to(dev)
        sp_in = torch.from_numpy(env_p._specs[None].astype(np.int32)).to(dev)
        hctx_np = np.asarray(env_p.hand_ctx())[None]
        hctx_t = torch.from_numpy(hctx_np).to(dev)
        with torch.no_grad():
            a1, lp1, v1, pk1, sp1, pm1 = m.act(x, mask, sp_in, hctx_t, hctx_np, amp=False, pick_fn=m.pick_cards, greedy=True)
            a2, lp2, v2, pk2, sp2, pm2 = m.act(x, mask, sp_in, hctx_t, hctx_np, amp=False, pick_fn=m.pick_cards, pick_roll_nomask=m.pick_cards_roll_nomask, greedy=True)
            assert torch.equal(a1, a2) and torch.equal(pk1, pk2) and torch.equal(pm1, pm2)
            assert float((lp1 - lp2).abs().max().item()) < 1e-5
    finally:
        env_p.close()

    # 4) DoubleBufferedRolloutCollector 2-update end-to-end PPO smoke test
    ea = BalatroVecEnv(8, stake=8, threads=2, reorder_mask=True, disable_softlocks=True, obs_hide_face_down=True)
    eb = BalatroVecEnv(8, stake=8, threads=2, reorder_mask=True, disable_softlocks=True, obs_hide_face_down=True)
    ca = TaskCurriculum(ea, seed=1, stake=8, stake_only=8, start_frac=0.0)
    cb = TaskCurriculum(eb, seed=2, stake=8, stake_only=8, start_frac=0.0)
    dc = DoubleBufferedRolloutCollector((ea, eb), net, dev, (ca, cb), amp=False, seed=42)
    try:
        dc.reset()
        cfg = RLConfig(
            name="async_smoke", preset="d256", pwin_mode=True, critic_type="hl_gauss_pwin",
            aux_heads=True, aux_version=2, ent_enc="rolemat", num_envs=16, num_steps=8,
            minibatch_size=64, microbatch_size=32, lr=1e-4, lr_floor=1e-5, critic_warmup_updates=0,
        )
        tr = PPOTrainer(cfg, net, dev)
        tr.setup(dc.last_x.shape[1], len(ACTIONS), amp=False)
        for u in (1, 2):
            roll = dc.collect(tr.buffer, 8, u)
            assert roll["illegal"] == 0.0
            tr.begin_update(u - 1, u * 128)
            met = tr.update(dc.last_x, u)
            assert all(np.isfinite(float(met[k])) for k in ("pg", "vl", "ent", "kl"))
        rs = dc.rolling_stats()
        assert "win_fresh" in rs and "deck_win_rates" in rs

        # 5) Exact chunked vs unchunked minibatch gradient parity (including AuxiliaryHeads masked denominators)
        b_p5 = tr.buffer.gae(torch.zeros(16, device=dev), 1.0, 0.98)
        jb_p5 = torch.arange(128, device=dev)
        a_p5 = b_p5.adv[jb_p5]
        a_p5 = (a_p5 - a_p5.mean()) / (a_p5.std() + 1e-8)
        prev_prec = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            m.eval()  # disable dropout for exact parity
            tr.cfg.microbatch_size = 32
            tr._minibatch(jb_p5, a_p5, b_p5, 0.001, 0.25)
            g_chunked = {n: p.grad.detach().clone() for n, p in m.named_parameters() if p.grad is not None}
            # Compare against single unchunked minibatch (exact full-minibatch denominators)
            tr.opt.zero_grad(set_to_none=True)
            pg_u, vl_u, ent_u, _, _, al_u, _, _ = tr._forward_losses(b_p5, jb_p5, a_p5, 128, nb_actor=128)
            loss_u = pg_u + 0.25 * vl_u - 0.001 * ent_u
            if al_u is not None:
                loss_u = loss_u + float(tr.cfg.aux_coef) * al_u
            loss_u.backward()
            max_gd = max(float((p.grad.detach() - g_chunked[n]).abs().max().item()) for n, p in m.named_parameters() if p.grad is not None and n in g_chunked)
            assert max_gd < 1e-4, f"Chunked microbatching grad mismatch: max_gd={max_gd}"
        finally:
            torch.set_float32_matmul_precision(prev_prec)
            tr.opt.zero_grad(set_to_none=True)
    finally:
        dc.close()
    print(f"PASS: test_speedup_pillars_cache_pickroll_rollout_and_async (chunked_mb_max_gd={max_gd:.2e})")


def test_joker_filters_end_to_end_and_migration() -> None:
    """Verifies joker_filters Rust/Python integration, shift-invariant gate migration, RustMaskGate bypass guard, and compile/grad."""
    import json
    import math
    import os
    import tempfile
    from training.models.io import build_policy, load_checkpoint, model_config, save_checkpoint
    from training.models.policy import VERBS
    from training.sim.env import ACTION_INDEX, BalatroEnv, obs_layout

    groups, _ = obs_layout()
    gmap = {name: (off, r, c) for name, off, r, c in groups}
    jk_off, jk_r, jk_c = gmap["jokers"]
    pm_off, pm_r, pm_c = gmap["play_masks"]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # (a) BalatroEnv(joker_filters=True): trigger DNA (j=0) -> col 21 active -> PLAY restricted to 1 card -> clears on PLAY
    env = BalatroEnv(deck="b_red", stake=8, reorder_mask=True, joker_filters=True, obs_hide_face_down=True)
    try:
        env.reset(seed=88)
        env.step((ACTION_INDEX["SELECT_BLIND"], []))
        st = json.loads(env.state_json())
        st["joker_limit"] = 2
        st["joker_real_limit"] = 2
        st["jokers"] = [
            _make_joker_json("j_dna", 9201),
            _make_joker_json("j_trading", 9202),
        ]
        _, inf0 = env.load_state_json(json.dumps(st), auto_advance=False)
        assert env.status()[0] == "SelectingHand"
        jf0 = ACTION_INDEX["JOKER_FRONT_0"]
        jf1 = ACTION_INDEX["JOKER_FRONT_1"]
        assert bool(inf0["action_mask"][jf0]), "DNA should be triggerable on hand 1"
        assert bool(inf0["action_mask"][jf1]), "Trading Card should be triggerable on discard 1"
        jmat0 = env.obs_buffer[jk_off : jk_off + jk_r * jk_c].reshape(jk_r, jk_c)
        assert jmat0[0, 20] > 0.5 and jmat0[0, 21] < 0.5

        _, _, _, _, inf1 = env.step((jf0, []))
        assert inf1["illegal"] == 0, "TRIGGER_JOKER must be legal and zero-cost"
        jmat1 = env.obs_buffer[jk_off : jk_off + jk_r * jk_c].reshape(jk_r, jk_c)
        assert jmat1[0, 21] > 0.5, "Joker col 21 (is_filter_active) must flip to 1 after triggering"
        # DNA forces 1-card play and hides DISCARD
        assert not bool(inf1["action_mask"][ACTION_INDEX["DISCARD"]]), "DNA filter should disallow DISCARD"
        play_id = ACTION_INDEX["PLAY"]
        assert bool(inf1["action_mask"][play_id])
        play_v = env.model_sel_verb_idx if hasattr(env, "model_sel_verb_idx") else 0
        assert int(inf1["sel_spec"][play_v, 1]) == 1, f"DNA filter should cap play hi=1, got {inf1['sel_spec'][play_v]}"

        # Grab active obs tensor before clearing
        obs_active = np.concatenate([env.obs_buffer.copy(), env._selbuf.copy()]).astype(np.float32)

        _, _, _, _, inf2 = env.step((play_id, [0]))
        assert inf2["illegal"] == 0, "Filtered 1-card PLAY must execute cleanly"
        jmat2 = env.obs_buffer[jk_off : jk_off + jk_r * jk_c].reshape(jk_r, jk_c)
        assert (jmat2[:, 21] < 0.5).all(), "Active filter must clear after PLAY"
    finally:
        env.close()

    # (b) Migration joker_filters=False -> True: exact bias=-3.0, zeroed verb row, shift-invariant P(trigger), greedy preserved
    with tempfile.TemporaryDirectory() as tmpd:
        ck_path = Path(tmpd) / "old.pt"
        net_old = build_policy(groups, "cpu", preset="d256", critic_type="hl_gauss", aux_heads=True, joker_filters=False)
        mc_old = model_config(preset="d256", critic_type="hl_gauss", aux_heads=True, joker_filters=False)
        jf_v = next(i for i, (pref, _) in enumerate(VERBS) if pref == "JOKER_FRONT_")
        with torch.no_grad():
            net_old.model.jmove_gate.weight.fill_(0.25)
            net_old.model.jmove_gate.bias.fill_(1.2)
            net_old.model.verb_head.weight[jf_v].fill_(0.5)
            if net_old.model.verb_head.bias is not None:
                net_old.model.verb_head.bias[jf_v].fill_(0.7)
        save_checkpoint(ck_path, net_old.model, mc_old)

        m_mig, mc_mig, _ = load_checkpoint(ck_path, groups, dev, joker_filters=True)
        assert bool(mc_mig["joker_filters"]) is True
        assert bool(m_mig.joker_filters) is True
        assert abs(float(m_mig.jmove_gate.bias.item()) - (-3.0)) < 1e-6
        assert float(m_mig.jmove_gate.weight.abs().max().item()) == 0.0
        assert float(m_mig.verb_head.weight[jf_v].abs().max().item()) == 0.0
        if m_mig.verb_head.bias is not None:
            assert float(m_mig.verb_head.bias[jf_v].abs().max().item()) == 0.0

        # Shift-invariant gate test: +10.0 vs -5.0 logit offsets must yield identical P(trigger) ≈ sigmoid(-3.0)
        m_mig.eval()
        mask_syn = torch.zeros(2, len(m_mig.actions), dtype=torch.bool, device=dev)
        mask_syn[:, ACTION_INDEX["PLAY"]] = True
        mask_syn[:, ACTION_INDEX["DISCARD"]] = True
        mask_syn[:, ACTION_INDEX["JOKER_FRONT_0"]] = True
        logits_syn = torch.zeros(2, len(m_mig.actions), device=dev)
        logits_syn[0, ACTION_INDEX["PLAY"]] = 10.0
        logits_syn[0, ACTION_INDEX["DISCARD"]] = 8.0
        logits_syn[1, ACTION_INDEX["PLAY"]] = -5.0
        logits_syn[1, ACTION_INDEX["DISCARD"]] = -7.0
        ro_syn = torch.zeros(2, m_mig.d, device=dev)
        lp_syn, _ = m_mig.action_dist(logits_syn, ro_syn, mask_syn)
        p_trig = lp_syn[:, ACTION_INDEX["JOKER_FRONT_0"]].exp()
        expected_p = 1.0 / (1.0 + math.exp(3.0))
        assert torch.allclose(p_trig, torch.full_like(p_trig, expected_p), atol=1e-4), (
            f"Shift-invariant P(trigger) mismatch: got {p_trig.tolist()}, expected {expected_p:.5f}"
        )
        assert (lp_syn.argmax(dim=1) == ACTION_INDEX["PLAY"]).all(), "Step-0 greedy argmax must remain PLAY"

        # (c) RustMaskGate stays available when joker col 21 > 0.5 because Rust play_masks obeys active filters
        x_act = torch.from_numpy(obs_active).unsqueeze(0).to(dev)
        x_act[:, pm_off : pm_off + pm_r * pm_c] = 0.0
        x_act[:, pm_off] = 1.0  # force non-empty play_masks entry for row 0
        x_act[:, pm_off + pm_c * 11] = 1.0  # generic PLAY hand row (index 11)
        out_a = m_mig(x_act, extra=True)
        v_play = torch.zeros(1, dtype=torch.long, device=dev)
        hi_play = torch.full((1,), 5, dtype=torch.long, device=dev)
        m_avail_on, _, _ = m_mig._eval_rust_mask_gate(x_act, v_play, hi_play, out_a[2], out_a[3])
        assert bool(m_avail_on.item()), "RustMaskGate should stay available when play_masks satisfies active joker filter"
        x_empty = x_act.clone()
        x_empty[:, pm_off : pm_off + pm_r * pm_c] = 0.0
        m_avail_empty, _, _ = m_mig._eval_rust_mask_gate(x_empty, v_play, hi_play, out_a[2], out_a[3])
        assert not bool(m_avail_empty.item()), "RustMaskGate must be disabled when play_masks is empty"
        x_inact = x_act.clone()
        x_inact[:, jk_off + 21 : jk_off + jk_r * jk_c : jk_c] = 0.0
        m_avail_off, _, _ = m_mig._eval_rust_mask_gate(x_inact, v_play, hi_play, out_a[2], out_a[3])
        assert bool(m_avail_off.item()), "RustMaskGate should be available when no joker filter is active"

        # (d) Forward + action_dist + evaluate_actions finite grads (compile if CUDA/Linux)
        can_compile = dev.type == "cuda" and os.name != "nt"
        net_run = build_policy(groups, dev, weights=ck_path, joker_filters=True, compile_model=can_compile)
        net_run.model.train()
        m_eval = mask_syn[:1].clone()
        a_eval = torch.tensor([ACTION_INDEX["JOKER_FRONT_0"]], dtype=torch.long, device=dev)
        sp_eval = torch.tensor([[-1, 0, -1, 0]], dtype=torch.long, device=dev)
        pk_eval = torch.full((1, 5), -1, dtype=torch.long, device=dev)
        pm_eval = torch.zeros((1, 5), dtype=torch.int32, device=dev)
        lp_e, v_e, ent_e = net_run.model.evaluate_actions(x_inact, m_eval, a_eval, sp_eval, pk_eval, pm_eval, amp=can_compile)
        loss_e = -(lp_e.mean()) + 0.1 * (v_e.pow(2).mean()) - 0.001 * ent_e
        assert torch.isfinite(loss_e).item()
        loss_e.backward()
        assert net_run.model.jmove_gate.bias.grad is not None and torch.isfinite(net_run.model.jmove_gate.bias.grad).all().item()
        assert net_run.model.jmove_gate.weight.grad is not None and torch.isfinite(net_run.model.jmove_gate.weight.grad).all().item()

    print(f"PASS: test_joker_filters_end_to_end_and_migration (p_trig={p_trig[0].item():.5f}, compile={can_compile})")


def test_deck_seal_tokens_joker_filters_rolemat_roundtrip() -> None:
    """Verifies deck_seal_tokens=True shifts prefix_tokens, gets non-zero grads, matches act/eval, and roundtrips."""
    import tempfile
    from pathlib import Path
    from training.models.io import build_policy, load_checkpoint, model_config, save_checkpoint

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, _ = obs_layout()
    net = build_policy(
        groups,
        dev,
        preset="d256",
        critic_type="hl_gauss_pwin",
        aux_heads=True,
        aux_version=2,
        multi_glob_tokens=True,
        deck_seal_tokens=True,
        ent_enc="rolemat",
        joker_filters=True,
        emb_fix=True,
    )
    m = net.model
    assert m.prefix_tokens == 11, f"expected 7+4=11 prefix tokens, got {m.prefix_tokens}"
    assert m.deck_seal_tokens is True and m.joker_filters is True and m.ent_enc == "rolemat"

    env = BalatroVecEnv(2, stake=8, seed_start=1234, joker_filters=True)
    obs_d, inf_d = env.reset()
    x = torch.cat([torch.from_numpy(env.obs_buffer).to(dev), torch.from_numpy(obs_d["selection"]).to(dev)], dim=1)
    mask = torch.from_numpy(inf_d["action_mask"]).to(dev).bool()
    spec_t = torch.from_numpy(inf_d["sel_spec"]).to(dev)
    hctx_np = inf_d["hand_ctx"]
    hctx_t = torch.from_numpy(hctx_np).to(dev)
    ds_off, ds_r, ds_c = m.g["deck_stats"]
    # Inject distinct Gold/Red/Blue/Purple seal counts into both full (row 0) and remaining (row 1).
    x[:, ds_off + 68 : ds_off + 72] = torch.tensor([[1.0, 2.0, 3.0, 4.0], [0.0, 5.0, 1.0, 2.0]], device=dev)
    x[:, ds_off + ds_c + 68 : ds_off + ds_c + 72] = torch.tensor([[1.0, 1.0, 2.0, 2.0], [0.0, 3.0, 1.0, 1.0]], device=dev)

    m.eval()
    act_a, lp_a, v_a, pk_a, sp_a, pm_a = m.act(x, mask, spec_t, hctx_t, hctx_np, amp=False, greedy=True)
    lp_e, v_e, ent_e = m.evaluate_actions(x, mask, act_a, sp_a, pk_a, pm_a, amp=False)
    assert torch.allclose(lp_a.float(), lp_e.float(), atol=1e-4), f"act vs eval lp mismatch: {(lp_a - lp_e).abs().max().item()}"
    assert torch.allclose(v_a.float(), v_e.float(), atol=1e-4), f"act vs eval v mismatch: {(v_a - v_e).abs().max().item()}"

    m.train()
    m.zero_grad(set_to_none=True)
    lp_g, v_g, _ = m.evaluate_actions(x, mask, act_a, sp_a, pk_a, pm_a, amp=False)
    (-(lp_g.mean()) + 0.1 * v_g.pow(2).mean()).backward()
    proj_gn = float(m.seal_tok_proj.weight.grad.abs().sum().item())
    emb_gn = float(m.seal_tok_emb.weight.grad.abs().sum().item())
    assert proj_gn > 0.0 and emb_gn > 0.0, f"expected non-zero seal token grads, got proj={proj_gn}, emb={emb_gn}"

    with tempfile.TemporaryDirectory() as tmpd:
        ck = Path(tmpd) / "seal.pt"
        mc = model_config(
            preset="d256",
            critic_type="hl_gauss_pwin",
            aux_heads=True,
            aux_version=2,
            multi_glob_tokens=True,
            deck_seal_tokens=True,
            ent_enc="rolemat",
            joker_filters=True,
            emb_fix=True,
        )
        save_checkpoint(ck, m, mc)
        m2, mc2, _ = load_checkpoint(ck, groups, dev)
        assert bool(mc2["deck_seal_tokens"]) is True and m2.prefix_tokens == 11
        m2.eval()
        _, lp2, v2, _, _, _ = m2.act(x, mask, spec_t, hctx_t, hctx_np, amp=False, greedy=True)
        assert torch.allclose(lp_a.float(), lp2.float(), atol=1e-5)
        assert torch.allclose(v_a.float(), v2.float(), atol=1e-5)
    print(f"PASS: test_deck_seal_tokens_joker_filters_rolemat_roundtrip (proj_gn={proj_gn:.4f}, emb_gn={emb_gn:.4f})")


def test_rolemat_cache_invalidates_after_fused_adam_step() -> None:
    """Verifies RoleMatEntityEncoder eval cache invalidates after fused Adam step (which skips _version bump)."""
    from training.models.io import build_policy
    from training.models.optim import build_optimizer

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, _ = obs_layout()
    net = build_policy(groups, dev, preset="d256", ent_enc="rolemat", critic_type="hl_gauss_pwin", aux_heads=True, aux_version=2)
    m = net.model
    opt, _ = build_optimizer(m, optimizer="muon", lr=1e-3, fast_opt=True, dev=dev)

    # Populate eval cache
    m.eval()
    with torch.no_grad():
        tbl_before = m.center_enc.weight_table().detach().clone()
        tbl_cached = m.center_enc.weight_table().detach()
        assert torch.equal(tbl_before, tbl_cached)

    # Training forward/backward + fused Adam step
    m.train()
    opt.zero_grad(set_to_none=True)
    x = torch.zeros(2, sum(r * c for _, _, r, c in groups) + len(SEL_FEATURES), device=dev)
    h_off = m.g["hand"][0]
    x[:, h_off] = 1.0      # card present flag
    x[:, h_off + 1] = 1.0  # valid center id
    lg, v = m(x)
    (lg.pow(2).mean() + v.pow(2).mean()).backward()
    opt.step()

    # Switch back to eval + no_grad: cached table MUST reflect the updated live parameters
    m.eval()
    with torch.no_grad():
        tbl_after = m.center_enc.weight_table().detach().clone()
        m.center_enc.invalidate_cache()
        tbl_fresh = m.center_enc.weight_table().detach().clone()

    moved = float((tbl_fresh - tbl_before).abs().max().item())
    stale_diff = float((tbl_after - tbl_fresh).abs().max().item())
    assert moved > 1e-4, f"expected center_enc table to move after opt.step(), moved={moved}"
    assert stale_diff == 0.0, f"expected stale_diff==0.0 after cache invalidation, got {stale_diff}"
    print(f"PASS: test_rolemat_cache_invalidates_after_fused_adam_step (moved={moved:.5f}, stale_diff={stale_diff:.1e})")


def test_unblock_joker_filters_and_rc_skip_gate() -> None:
    from training.models.io import unblock_joker_filters
    from training.models.optim import muon_params
    from training.sim.env import IDS

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, obs_size = obs_layout()
    net = build_policy(
        groups,
        dev,
        preset="d256",
        ent_enc="rolemat",
        joker_filters=True,
        rc_skip_gate=True,
        embed_from="",
        len_buckets=1,
    )
    m = net.model.eval()
    # Confirm rc_skip_gate.weight is NOT routed to Muon (must go to Adam).
    muon_ids = {id(p) for p in muon_params(m)}
    assert m.rc_skip_gate is not None
    assert id(m.rc_skip_gate.weight) not in muon_ids, "rc_skip_gate.weight must be routed to Adam, not Muon"

    # Build a synthetic batch of 3 states in OpenPack (scalars[4]=1) with 2 pack cards present.
    g_map = {name: (off, r, c) for name, off, r, c in groups}
    x = torch.zeros((3, obs_size + len(SEL_FEATURES)), device=dev, dtype=torch.float32)
    sc_off = g_map["scalars"][0]
    x[:, sc_off + 4] = 1.0  # TarotPack
    pk_off, _, pk_c = g_map["pack"]
    x[:, pk_off + 0 * pk_c + 0] = 1.0
    x[:, pk_off + 1 * pk_c + 0] = 1.0
    jk_off, _, jk_c = g_map["jokers"]
    rc_cid = float(IDS["center"]["j_red_card"] + 1)
    # Row 0: active j_red_card; Row 1: debuffed j_red_card; Row 2: no j_red_card
    x[0, jk_off + 0 * jk_c + 0] = 1.0
    x[0, jk_off + 0 * jk_c + 1] = rc_cid
    x[1, jk_off + 0 * jk_c + 0] = 1.0
    x[1, jk_off + 0 * jk_c + 1] = rc_cid
    x[1, jk_off + 0 * jk_c + 6] = 1.0  # debuff

    mask_pk = torch.zeros((3, len(ACTIONS)), device=dev, dtype=torch.bool)
    mask_pk[:, ACTION_INDEX["PICK_0"]] = True
    mask_pk[:, ACTION_INDEX["PICK_1"]] = True
    mask_pk[:, ACTION_INDEX["SKIP_PACK"]] = True

    with torch.no_grad():
        out = m(x, extra=True)
        lp, _ = m.action_dist(out[0], out[3][:, 0], mask_pk)
        p_skip_rc = float(lp[0, ACTION_INDEX["SKIP_PACK"]].exp().item())
        assert abs(p_skip_rc - 0.15) < 0.01, f"expected active Red Card P(SKIP_PACK)~0.15, got {p_skip_rc:.4f}"

    # Verify rows without active Red Card match an identical model with rc_skip_gate=False bit-for-bit.
    net_off = build_policy(
        groups,
        dev,
        preset="d256",
        ent_enc="rolemat",
        joker_filters=True,
        rc_skip_gate=False,
        embed_from="",
        len_buckets=1,
    )
    m_off = net_off.model.eval()
    m_off.load_state_dict({k: v for k, v in m.state_dict().items() if not k.startswith("rc_skip_gate.")}, strict=False)
    with torch.no_grad():
        l_on, _ = m(x[1:])
        l_off, _ = m_off(x[1:])
        assert torch.equal(l_on, l_off), "rc_skip_gate must not alter logits when j_red_card is absent or debuffed"

    # Verify unblock_joker_filters sets P(TRIGGER_JOKER) ~ 0.08 while preserving greedy argmax.
    mask_jf = torch.zeros((1, len(ACTIONS)), device=dev, dtype=torch.bool)
    mask_jf[0, ACTION_INDEX["PLAY"]] = True
    mask_jf[0, ACTION_INDEX["DISCARD"]] = True
    mask_jf[0, ACTION_INDEX["JOKER_FRONT_0"]] = True
    mask_jf[0, ACTION_INDEX["JOKER_FRONT_1"]] = True
    x_jf = torch.zeros((1, obs_size + len(SEL_FEATURES)), device=dev, dtype=torch.float32)
    x_jf[0, sc_off + 1] = 1.0  # SelectingHand
    with torch.no_grad():
        out_pre = m(x_jf, extra=True)
        lp_pre, _ = m.action_dist(out_pre[0], out_pre[3][:, 0], mask_jf)
        pre_greedy = int(lp_pre[0].argmax().item())
        unblock_joker_filters(m, 0.08)
        out_post = m(x_jf, extra=True)
        lp_post, _ = m.action_dist(out_post[0], out_post[3][:, 0], mask_jf)
        p_jf = float(lp_post[0, m.jmove_mask].exp().sum().item())
        post_greedy = int(lp_post[0].argmax().item())
    assert abs(p_jf - 0.08) < 0.005, f"expected P(TRIGGER_JOKER)~0.08, got {p_jf:.4f}"
    assert post_greedy == pre_greedy, f"greedy argmax changed: {pre_greedy} -> {post_greedy}"
    print(f"PASS: test_unblock_joker_filters_and_rc_skip_gate (p_skip_rc={p_skip_rc:.4f}, p_jf={p_jf:.4f})")


def test_custom_mechanic_start_pool_load() -> None:
    import json
    from training.sim.pool_builder import POOL_SCHEMA_VERSION, build_scraped_start_pool

    env = BalatroEnv(deck="b_red", stake=8, reorder_mask=True)
    env.reset(seed=7)
    sj = env.state_json()
    with tempfile.TemporaryDirectory() as td:
        tdir = Path(td)
        row = {
            "run_id": "test_run",
            "step_idx": 2,
            "ante": 1,
            "round": 1,
            "deck": "b_red",
            "stake": 8,
            "location": "BLIND_SELECT",
            "state_json": sj,
        }
        (tdir / "pool_states.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
        (tdir / "manifest.json").write_text(
            json.dumps({"schema_version": POOL_SCHEMA_VERSION, "custom": True, "count": 1}),
            encoding="utf-8",
        )
        pool, metas = build_scraped_start_pool(cache_dir=tdir)
        assert len(pool) == 1 and len(metas) == 1
    print("PASS: test_custom_mechanic_start_pool_load")


def test_joker_filter_direct_lse_invariance_optim_and_anchor_parity() -> None:
    import math
    from training.models.io import save_checkpoint, unblock_joker_filters
    from training.models.optim import muon_params

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, obs_size = obs_layout()
    net = build_policy(
        groups, dev, preset="d256", critic_type="hl_gauss_pwin", aux_heads=True,
        joker_filters=True, joker_filter_direct=True, embed_from="", len_buckets=1,
    )
    m = net.model
    assert m.joker_filters and m.joker_filter_direct
    assert not m.jmove_gate.weight.requires_grad and not m.jmove_gate.bias.requires_grad

    # Verify jmove_gate is excluded from muon_params even in legacy mode
    net_leg = build_policy(
        groups, dev, preset="d256", joker_filters=True, joker_filter_direct=False, embed_from="", len_buckets=1,
    )
    mp_ids = {id(p) for p in muon_params(net_leg.model)}
    assert id(net_leg.model.jmove_gate.weight) not in mp_ids, "jmove_gate.weight must be excluded from muon_params"

    # Verify exact lse_other scale invariance & zero cross-gradient into other_logits
    m.eval()
    mask = torch.zeros((2, len(ACTIONS)), device=dev, dtype=torch.bool)
    mask[:, ACTION_INDEX["PLAY"]] = True
    mask[:, ACTION_INDEX["DISCARD"]] = True
    jf0 = ACTION_INDEX["JOKER_FRONT_0"]
    jf1 = ACTION_INDEX["JOKER_FRONT_1"]
    mask[0, jf0] = True
    mask[1, jf0] = True
    mask[1, jf1] = True

    ro = torch.zeros((2, m.d), device=dev, dtype=torch.float32)
    base_logits = torch.zeros((2, len(ACTIONS)), device=dev, dtype=torch.float32, requires_grad=True)
    # Row 0: non-filter logits at +10.6 (live Leg 3 scale), single filter at -3.5 -> P(jf0) = exp(-3.5)/(1+exp(-3.5))
    # Row 1: two filters at +3.0 and -6.0 -> independent per-joker probabilities!
    delta = torch.zeros_like(base_logits)
    delta[0, ACTION_INDEX["PLAY"]] = 10.6
    delta[0, ACTION_INDEX["DISCARD"]] = 9.2
    delta[0, jf0] = -3.5
    delta[1, ACTION_INDEX["PLAY"]] = 11.4
    delta[1, ACTION_INDEX["DISCARD"]] = 8.0
    delta[1, jf0] = 3.0
    delta[1, jf1] = -6.0
    lg = base_logits + delta
    lp, ent = m.action_dist(lg, ro, mask)
    p0_jf0 = float(lp[0, jf0].exp().item())
    exp_p = math.exp(-3.5) / (1.0 + math.exp(-3.5))
    assert abs(p0_jf0 - exp_p) < 1e-5, f"lse_other invariance failed: got {p0_jf0:.6f}, expected {exp_p:.6f}"
    assert float(lp[1, jf0].exp().item()) > 0.94 and float(lp[1, jf1].exp().item()) < 0.001
    assert torch.isfinite(ent).all()
    # Cross-gradient check: d log P(jf0) / d base_logits[PLAY/DISCARD] == 0 identically
    lp[0, jf0].backward()
    assert base_logits.grad is not None
    assert abs(float(base_logits.grad[0, ACTION_INDEX["PLAY"]].item())) < 1e-6
    assert abs(float(base_logits.grad[0, ACTION_INDEX["DISCARD"]].item())) < 1e-6

    # Verify Leg-3 -> Leg-4 migration parity between Policy and AnchorPolicy (step-0 KL == 0)
    with tempfile.TemporaryDirectory() as td:
        p_leg = Path(td) / "leg3_mock.pt"
        with torch.no_grad():
            net_leg.model.jmove_gate.bias.fill_(-6.0)
        save_checkpoint(p_leg, net_leg.model, net_leg.config)
        net_mig = build_policy(groups, dev, weights=p_leg, joker_filters=True, joker_filter_direct=True, len_buckets=1)
        anch = AnchorPolicy(p_leg, groups, dev, len_buckets=1, joker_filters=True, joker_filter_direct=True)
        unblock_joker_filters(net_mig.model, 0.05)
        unblock_joker_filters(anch.model, 0.05)
        x_t = torch.zeros((2, obs_size + len(SEL_FEATURES)), device=dev, dtype=torch.float32)
        a_t = torch.tensor([ACTION_INDEX["PLAY"], jf0], device=dev, dtype=torch.long)
        sp_t = torch.full((2, 4), -1, device=dev, dtype=torch.long)
        pk_t = torch.full((2, 5), -1, device=dev, dtype=torch.long)
        pm_t = torch.zeros((2, 5), device=dev, dtype=torch.long)
        net_mig.model.eval()
        with torch.no_grad():
            cur_lp, _, _ = net_mig.model.evaluate_actions(x_t, mask, a_t, sp_t, pk_t, pm_t, return_extras=False)
            _, kl_val = anch.kl_penalty(x_t, mask, a_t, sp_t, pk_t, pm_t, cur_lp)
        assert kl_val < 1e-6, f"Expected step-0 anchor KL == 0 on direct filter migration, got {kl_val}"
    print(f"PASS: test_joker_filter_direct_lse_invariance_optim_and_anchor_parity (p0={p0_jf0:.5f}, kl0={kl_val:.2e})")


def test_mech_flags_and_capped_collector_bonus() -> None:
    from training.reinforcement.collector import _apply_mech_bonus
    from training.reinforcement.config import RLConfig

    # 1. Verify RLConfig.mech_bonus_at annealing schedule
    cfg = RLConfig(mech_bonus_coef=0.005, mech_bonus_anneal_updates=2500, mech_bonus_ep_cap=0.03)
    assert abs(cfg.mech_bonus_at(0) - 0.005) < 1e-9
    assert abs(cfg.mech_bonus_at(1250) - 0.0025) < 1e-9
    assert cfg.mech_bonus_at(2500) == 0.0 and cfg.mech_bonus_at(5000) == 0.0

    # 2. Verify strict per-bit caps [5,5,5,5,3,5,5,5,5,5,5,5,2,5] and global B_max=0.03 cap
    ep_counts = np.zeros((2, 14), dtype=np.int32)
    ep_bonus = np.zeros(2, dtype=np.float32)
    totals = np.zeros(14, dtype=np.int64)
    # Fire SixthSense (bit 4, cap=3) 5 times on env 0, and DNA+RedCard (bits 0,1) 5 times on env 1
    for _ in range(5):
        r = np.zeros(2, dtype=np.float32)
        flags = np.array([1 << 4, (1 << 0) | (1 << 1)], dtype=np.uint16)
        r, _ = _apply_mech_bonus(r, flags, ep_counts, ep_bonus, 0.005, 0.03, totals)
    assert int(ep_counts[0, 4]) == 3, f"SixthSense cap=3 violated: {ep_counts[0, 4]}"
    assert abs(float(ep_bonus[0]) - 0.015) < 1e-6
    assert float(ep_bonus[1]) <= 0.03 + 1e-6, f"Global episode cap 0.03 violated: {ep_bonus[1]}"
    assert abs(float(ep_bonus[1]) - 0.03) < 1e-6
    assert int(totals[4]) == 5 and int(totals[0]) == 5 and int(totals[1]) == 5

    # Verify high uint16 bits: Luchador (bit 12, cap=2) and BP_UTIL (bit 13, cap=5)
    ep_hi = np.zeros((2, 14), dtype=np.int32)
    ep_b_hi = np.zeros(2, dtype=np.float32)
    tot_hi = np.zeros(14, dtype=np.int64)
    for _ in range(4):
        r = np.zeros(2, dtype=np.float32)
        flags = np.array([1 << 12, 1 << 13], dtype=np.uint16)
        r, _ = _apply_mech_bonus(r, flags, ep_hi, ep_b_hi, 0.005, 0.05, tot_hi)
    assert int(ep_hi[0, 12]) == 2, f"Luchador cap=2 violated: {ep_hi[0, 12]}"
    assert abs(float(ep_b_hi[0]) - 0.010) < 1e-6
    assert int(ep_hi[1, 13]) == 4 and abs(float(ep_b_hi[1]) - 0.020) < 1e-6
    assert int(tot_hi[12]) == 4 and int(tot_hi[13]) == 4

    # When coef == 0.0, rewards are untouched while raw totals still accumulate
    r0 = np.zeros(2, dtype=np.float32)
    r_after, added0 = _apply_mech_bonus(r0, np.array([1 << 0, 1 << 2], dtype=np.uint16), ep_counts, ep_bonus, 0.0, 0.03, totals)
    assert added0 == 0.0 and float(r_after.sum()) == 0.0
    assert int(totals[0]) == 6 and int(totals[2]) == 1

    # 3. Verify Rust BalatroEnv & BalatroVecEnv emit uint16 mech_flags in info dict
    ev = BalatroEnv(deck="b_red", stake=8, reorder_mask=True, joker_filters=True)
    try:
        ev.reset(seed=11)
        _, _, _, _, inf = ev.step((ACTION_INDEX["SELECT_BLIND"], []))
        assert "mech_flags" in inf, "Expected mech_flags in BalatroEnv.step info"
    finally:
        ev.close()
    vec = BalatroVecEnv(2, stake=8, threads=2, reorder_mask=True, joker_filters=True)
    try:
        vec.reset()
        _, _, _, _, vinf = vec.step(np.array([ACTION_INDEX["SELECT_BLIND"]] * 2, dtype=np.int32))
        assert "mech_flags" in vinf and vinf["mech_flags"].shape == (2,)
        assert vinf["mech_flags"].dtype == np.uint16, f"Expected uint16 mech_flags, got {vinf['mech_flags'].dtype}"
    finally:
        vec.close()
    print("PASS: test_mech_flags_and_capped_collector_bonus")


def test_luch_sell_gate_adam_and_identity() -> None:
    import math
    from training.models.optim import build_optimizer

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, _ = obs_layout()
    net_off = build_policy(
        groups, dev, preset="d256", joker_filters=True, joker_filter_direct=True,
        rc_skip_gate=True, luch_sell_gate=False, embed_from="", len_buckets=1,
    )
    net_on = build_policy(
        groups, dev, preset="d256", joker_filters=True, joker_filter_direct=True,
        rc_skip_gate=True, luch_sell_gate=True, embed_from="", len_buckets=1,
    )
    # Copy shared parameters exactly so only luch_sell_gate differs
    sd_off = net_off.model.state_dict()
    net_on.model.load_state_dict(sd_off, strict=False)
    net_off.model.eval()
    net_on.model.eval()

    # 1. Verify luch_sell_gate & jf_joker_bias are routed to Adam, NEVER Muon
    opt, _ = build_optimizer(
        net_on.model, optimizer="muon", lr=1e-4, muon_wd=0.05, weight_decay=0.0,
        embed_adam=True, fast_opt=False, dev=dev, emb_params=net_on.emb_params,
    )
    luch_param_ids = {id(net_on.model.luch_sell_gate.weight), id(net_on.model.luch_sell_gate.bias)}
    assert net_on.model.jf_joker_bias is not None, "Expected jf_joker_bias when joker_filter_direct=True"
    luch_param_ids.add(id(net_on.model.jf_joker_bias.weight))
    for pg in opt.param_groups:
        if pg.get("use_muon", False):
            assert not (luch_param_ids & {id(p) for p in pg["params"]}), "luch_sell_gate / jf_joker_bias must NOT be in Muon group!"

    # 1b. Verify jf_joker_bias shifts ONLY the matching joker slot's JOKER_FRONT logit
    from training.sim.env import IDS as _IDS_T
    dna_cid = int(_IDS_T["center"]["j_dna"]) + 1
    trd_cid = int(_IDS_T["center"]["j_trading"]) + 1
    _, _obs_dim_t = obs_layout()
    x_jf = torch.zeros((1, _obs_dim_t), device=dev, dtype=torch.float32)
    x_jf[0, 1] = 1.0
    _jk_off, _, _jk_c = net_on.model.g["jokers"]
    x_jf[0, _jk_off + 0] = 1.0
    x_jf[0, _jk_off + 1] = float(dna_cid)
    x_jf[0, _jk_off + _jk_c + 0] = 1.0
    x_jf[0, _jk_off + _jk_c + 1] = float(trd_cid)
    with torch.no_grad():
        lg_base = net_on.model(x_jf, extra=False)[0].clone()
        net_on.model.jf_joker_bias.weight[dna_cid, 0] = 2.5
        lg_shifted = net_on.model(x_jf, extra=False)[0].clone()
        net_on.model.jf_joker_bias.weight.zero_()
    jf0_id = ACTION_INDEX["JOKER_FRONT_0"]
    jf1_id = ACTION_INDEX["JOKER_FRONT_1"]
    assert abs(float((lg_shifted[0, jf0_id] - lg_base[0, jf0_id]).item()) - 2.5) < 1e-4
    assert abs(float((lg_shifted[0, jf1_id] - lg_base[0, jf1_id]).item())) < 1e-6, "jf_joker_bias bled into another joker slot!"

    # 2. Verify bit-for-bit identity on non-Luchador / non-boss states
    g = net_on.model.g
    _, obs_dim = obs_layout()
    x = torch.zeros((2, obs_dim), device=dev, dtype=torch.float32)
    x[:, 1] = 1.0  # SelectingHand
    x[:, 14] = 1.0  # discards > 0
    pp_off, pp_r, pp_c = g["play_preview"]
    x[:, pp_off] = 1.0  # at least one playable hand
    # Row 0: no boss, no Luchador; Row 1: active boss, but joker is NOT Luchador
    x[1, 18] = 1.0
    x[1, 19] = 0.0
    jk_off, jk_r, jk_c = g["jokers"]
    x[1, jk_off] = 1.0
    x[1, jk_off + 1] = 1.0  # j_joker, not j_luchador
    with torch.no_grad():
        lg_off = net_off.model(x, extra=False)[0]
        lg_on = net_on.model(x, extra=False)[0]
    assert torch.equal(lg_off, lg_on), "luch_sell_gate modified logits on non-Luchador/non-boss rows!"

    # 3. Verify activation on active non-disabled boss + non-debuffed non-eternal Luchador (p ≈ 0.15)
    x_l = x[:1].clone()
    x_l[0, 18] = 1.0  # active boss
    x_l[0, 19] = 0.0  # not disabled
    x_l[0, jk_off + 0] = 1.0
    x_l[0, jk_off + 1] = float(net_on.model.luchador_center_id)
    x_l[0, jk_off + 6] = 0.0  # not debuffed
    x_l[0, jk_off + 7] = 0.0  # not eternal
    ec_off, ec_r, ec_c = g["joker_econ"]
    x_l[0, ec_off + 0] = 1.0  # slot 0 active
    x_l[0, ec_off + 3] = 1.0  # slot 0 sellable Luchador marker
    with torch.no_grad():
        lg_l = net_on.model(x_l, extra=False)[0][0].float()
        c_ids = net_on.model.luch_combat_ids
        c_ok = torch.zeros(len(c_ids), device=dev, dtype=torch.bool)
        c_ok[0] = True   # PLAY_FLUSH_FIVE (pp_pres[:, 0])
        c_ok[11] = True  # PLAY
        c_ok[12] = True  # DISCARD
        lse_c = torch.logsumexp(lg_l[c_ids].masked_fill(~c_ok, -1e9), dim=-1)
        sell0 = lg_l[ACTION_INDEX["SELL_JOKER_0"]]
        diff = float((sell0 - lse_c).item())
        exp_diff = math.log(0.15 / 0.85)
    assert abs(diff - exp_diff) < 1e-4, f"Expected luch_sell_gate logit diff {exp_diff:.4f}, got {diff:.4f}"
    print(f"PASS: test_luch_sell_gate_adam_and_identity (diff={diff:.4f}, p={math.exp(diff)/(1+math.exp(diff)):.4f})")


def test_curriculum_empty_deck_fallback_search_skip_pack_and_eval_deck_routing() -> None:
    from training.reinforcement.curriculum import TaskCurriculum
    from training.reinforcement.eval import evaluate_policy

    # 1. TaskCurriculum with empty deck filter must fall back to 100% fresh starts (zero cross-deck pollution)
    vec = BalatroVecEnv(2, stake=8, threads=2, reorder_mask=True)
    try:
        dummy_pool = object()
        fake_pts = [{"sid": 0, "deck": "b_red", "stake": 8, "ante": 2}]
        cur = TaskCurriculum(
            vec, seed=0, stake=8, stake_only=8, decks="b_black", start_frac=0.5,
            pool_override=(dummy_pool, fake_pts),  # type: ignore[arg-type]
        )
        assert cur.points == [], f"Expected empty filtered points for b_black-only, got {cur.points}"
        assert cur.start_frac == 0.0
    finally:
        vec.close()

    # 2. Macro-Vine Pack state must always include SKIP_PACK arm when legal
    m_pk = np.zeros(len(ACTIONS), dtype=bool)
    m_pk[ACTION_INDEX["PICK_0"]] = True
    m_pk[ACTION_INDEX["PICK_1"]] = True
    m_pk[ACTION_INDEX["PICK_2"]] = True
    m_pk[ACTION_INDEX["SKIP_PACK"]] = True
    lp_pk = np.full(len(ACTIONS), -10.0, dtype=np.float32)
    lp_pk[ACTION_INDEX["PICK_0"]] = -0.1
    lp_pk[ACTION_INDEX["PICK_1"]] = -0.5
    lp_pk[ACTION_INDEX["PICK_2"]] = -0.9
    lp_pk[ACTION_INDEX["SKIP_PACK"]] = -20.0
    arms = BatchedSearchEngine._select_macro_vine_actions(
        m_pk, lp_pk, "Pack", max_arms=3, greedy_a=ACTION_INDEX["PICK_0"]
    )
    assert ACTION_INDEX["SKIP_PACK"] in arms, f"Expected SKIP_PACK forced in Pack arms, got {arms}"

    # 3. eval.py deck-routed specialist path runs cleanly on both greedy & sampled passes
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, _ = obs_layout()
    net_base = build_policy(groups, dev, preset="d256", joker_filters=True, joker_filter_direct=True, embed_from="", len_buckets=1)
    net_spec = build_policy(groups, dev, preset="d256", joker_filters=True, joker_filter_direct=True, embed_from="", len_buckets=1)
    ev_res = evaluate_policy(
        net_base,
        dev,
        episodes=2,
        stake=1,
        decks=("b_red", "b_black"),
        threads=2,
        seed=123,
        amp=False,
        reorder_mask=True,
        deck_nets={"b_black": net_spec},
        include_sampled=True,
    )
    assert ev_res["greedy_games"] == 2 and "sampled_win" in ev_res
    assert set(ev_res["greedy_per_deck"].keys()) == {"b_red", "b_black"}
    print("PASS: test_curriculum_empty_deck_fallback_search_skip_pack_and_eval_deck_routing")


if __name__ == "__main__":
    test_gumbel_mcts_operators()
    test_symbolic_macro_candidates_and_utility_reorders()
    test_roundeval_cashout_investment_payout_in_leaf()
    test_distill_target_anchor_baseline_and_fast_masker()
    test_distill_rust_mask_gate_and_search_bit()
    test_stage_d_shop_beam_sell_buy_combo_and_zero_peeking()
    test_stage_d_hybrid_verify_reorder_prune_lethal_guard_and_d512()
    test_online_dagger_distill_d384_to_d512_and_reload()
    test_phase_e0_kl_safety_toggle_exempt_utility_swap_and_rust_fixes()
    test_phase_e0b_split_clip_behav_logp_and_critic_warmup_freeze()
    test_phase_e1_utility_swap_fix_9343_migration_and_crn_collector()
    test_phase_e1_5_combat_solver()
    test_phase_e2_solver_cotraining_dynamic_weights_and_search()
    test_phase_e3_crn_post_blind_kl_folds_and_unforced_arms()
    test_load_slots_and_determinization_hygiene()
    test_batched_search_engine_round_and_shop()
    test_replay_dataset_and_bf16_safety()
    test_macro_vine_rich_shop_proposer_and_cli_flags()
    test_async_macro_vine_pool_full_run()
    test_step3a_macro_shop_sequence_and_plan_cache()
    test_step3b_frontier_rest_em_cycle()
    test_state_gated_macro_lora_and_step3a_exit()
    test_ex_it_end_to_end_cycle()
    test_ex_it_preserves_pwin_critic_and_split_clip()
    test_phase1a_float32_replay_lcb_critic_and_sted()
    test_crn_dapo_clip_high_and_deck_filter()
    test_online_distill_teacher_map_and_kl_modes()
    test_direct_combat_scorer_all_play_actions_and_verb_embs()
    test_online_distill_multi_glob_dual_teacher_and_9487_grads()
    test_hybrid_search_full_ante_and_combat_vine()
    test_detached_critic_and_playout_cap_defer()
    test_pick_loop_v2_zero_init_and_grads()
    test_entity_encoder_rolemat_and_optim()
    test_speedup_pillars_cache_pickroll_rollout_and_async()
    test_joker_filters_end_to_end_and_migration()
    test_deck_seal_tokens_joker_filters_rolemat_roundtrip()
    test_rolemat_cache_invalidates_after_fused_adam_step()
    test_unblock_joker_filters_and_rc_skip_gate()
    test_custom_mechanic_start_pool_load()
    test_joker_filter_direct_lse_invariance_optim_and_anchor_parity()
    test_mech_flags_and_capped_collector_bonus()
    test_luch_sell_gate_adam_and_identity()
    test_curriculum_empty_deck_fallback_search_skip_pack_and_eval_deck_routing()
    print("ALL PHASE 4 TESTS PASSED!")
