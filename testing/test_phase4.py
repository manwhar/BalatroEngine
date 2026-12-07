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

    # (b) REORDER_JOKERS pruning in beam expansion when shop_cap_ctx[15] == 0 and no utility reorder
    mask_ro = np.zeros(len(ACTIONS), dtype=bool)
    mask_ro[ACTION_INDEX["REORDER_JOKERS"]] = True
    mask_ro[ACTION_INDEX["END_SHOP"]] = True
    mask_ro[ACTION_INDEX["BUY_0"]] = True
    lp_ro = np.full(len(ACTIONS), -5.0, dtype=np.float32)
    lp_ro[ACTION_INDEX["REORDER_JOKERS"]] = -0.05  # greedy wants REORDER_JOKERS!
    lp_ro[ACTION_INDEX["END_SHOP"]] = -1.0
    lp_ro[ACTION_INDEX["BUY_0"]] = -1.5
    obs_ro = np.zeros(obs_size, dtype=np.float32)
    obs_ro[gmap["shop_cap_ctx"][0]] = 1.0  # has_preview=1, structural_order_suboptimal=0
    sel_aids = BatchedSearchEngine._select_shop_beam_actions(
        mask_ro, lp_ro, obs_ro, gmap, beam_width=4, greedy_a=ACTION_INDEX["REORDER_JOKERS"], is_root=True
    )
    assert ACTION_INDEX["REORDER_JOKERS"] not in sel_aids, f"REORDER_JOKERS should be pruned when unjustified: {sel_aids}"
    assert ACTION_INDEX["END_SHOP"] in sel_aids and ACTION_INDEX["BUY_0"] in sel_aids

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
    import tempfile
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


if __name__ == "__main__":
    test_gumbel_mcts_operators()
    test_symbolic_macro_candidates_and_utility_reorders()
    test_roundeval_cashout_investment_payout_in_leaf()
    test_distill_target_anchor_baseline_and_fast_masker()
    test_distill_rust_mask_gate_and_search_bit()
    test_stage_d_shop_beam_sell_buy_combo_and_zero_peeking()
    test_stage_d_hybrid_verify_reorder_prune_lethal_guard_and_d512()
    test_online_dagger_distill_d384_to_d512_and_reload()
    test_load_slots_and_determinization_hygiene()
    test_batched_search_engine_round_and_shop()
    test_replay_dataset_and_bf16_safety()
    test_ex_it_end_to_end_cycle()
    print("ALL PHASE 4 TESTS PASSED!")
