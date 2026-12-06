"""Rigorous validation suite for Phase 3 (`P(win)` Objective & Transition Guardrails):
- `RLConfig` reward/anchor schedules & `--pwin-mode` CLI preset + explicit overrides
- `AnchorPolicy` zero-KL identity, positive divergence KL, and gradient descent toward anchor
- `RolloutCollector` dynamic `reward_blind` annealing & strict 0/1 episode returns (`endless_ante=8`)
- End-to-end `PPOTrainer` updates with `hl_gauss + aux_heads + gae_lambda=0.98 + AnchorPolicy`
"""

from __future__ import annotations

import numpy as np
import torch

from training.models.io import build_policy, unblock_skip_blind
from training.reinforcement.anchor import AnchorPolicy
from training.reinforcement.collector import RolloutCollector
from training.reinforcement.config import RLConfig
from training.reinforcement.curriculum import TaskCurriculum
from training.reinforcement.ppo import PPOTrainer
from training.reinforcement.rollout import RolloutBuffer
from training.reinforcement.train import parse_args
from training.sim.env import ACTIONS, BalatroVecEnv, SEL_FEATURES, obs_layout


def test_phase3_config_and_cli_preset() -> None:
    cfg_default = RLConfig()
    assert cfg_default.reward_blind == 1.0
    assert cfg_default.reward_blind_at(0) == 1.0
    assert cfg_default.anchor_kl_at(0) == 0.0
    assert not cfg_default.uses_dynamic_reward_shaping()

    # `--pwin-mode` preset
    cfg = parse_args(["--pwin-mode", "--weights", "dummy.pt", "--name", "p3_test"])
    assert cfg.pwin_mode is True
    assert cfg.endless_ante == 8
    assert cfg.win_log is False
    assert cfg.reward_win == 1.0
    assert cfg.reward_lose == 0.0
    assert cfg.reward_lose_partial is False
    assert cfg.reward_blind == 0.5
    assert cfg.reward_blind_end == 0.0
    assert cfg.reward_blind_anneal_updates == 750
    assert abs(cfg.gae_lambda - 0.98) < 1e-6
    assert cfg.critic_type == "hl_gauss"
    assert cfg.aux_heads is True
    assert abs(cfg.anchor_kl_coef - 0.02) < 1e-6
    assert cfg.anchor_kl_anneal_updates == 1000
    assert cfg.critic_warmup_updates == 150
    assert cfg.uses_dynamic_reward_shaping() is True

    # Schedule monotonicity
    assert abs(cfg.reward_blind_at(0) - 0.5) < 1e-6
    assert abs(cfg.reward_blind_at(375) - 0.25) < 1e-6
    assert cfg.reward_blind_at(750) == 0.0 and cfg.reward_blind_at(1200) == 0.0
    assert abs(cfg.anchor_kl_at(0) - 0.02) < 1e-6
    assert abs(cfg.anchor_kl_at(500) - 0.01) < 1e-6
    assert cfg.anchor_kl_at(1000) == 0.0

    # Explicit overrides take priority over `--pwin-mode`
    cfg_ovr = parse_args([
        "--pwin-mode",
        "--weights", "dummy.pt",
        "--reward-blind", "0.0",
        "--reward-blind-anneal-updates", "0",
        "--anchor-kl-coef", "0.05",
        "--critic-warmup-updates", "50",
    ])
    assert cfg_ovr.reward_blind == 0.0
    assert cfg_ovr.uses_dynamic_reward_shaping() is False
    assert abs(cfg_ovr.anchor_kl_coef - 0.05) < 1e-6
    assert cfg_ovr.critic_warmup_updates == 50
    print("PASS: test_phase3_config_and_cli_preset")


def test_anchor_policy_kl_and_gradients() -> None:
    torch.manual_seed(0)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, obs_size = obs_layout()
    net = build_policy(groups, dev, preset="d256", critic_type="hl_gauss", aux_heads=True, embed_from="", len_buckets=1)
    anchor = AnchorPolicy.from_model(net.model)

    # Anchor model must stay frozen
    assert all(not p.requires_grad for p in anchor.model.parameters())

    env = BalatroVecEnv(4, stake=8, endless_ante=8, threads=2, seed_start=101, reorder_mask=True)
    try:
        o, info = env.reset()
        xb = torch.cat(
            [torch.from_numpy(env.obs_buffer).to(dev), torch.from_numpy(o["selection"]).to(dev)],
            dim=1,
        )
        mask = torch.from_numpy(info["action_mask"]).to(dev)
        spec = torch.from_numpy(info["sel_spec"]).to(dev).long()
        hctx = torch.from_numpy(info["hand_ctx"]).to(dev)

        a, _, _, pk, sp, pm = net.model.act(xb, mask, spec, hctx, info["hand_ctx"], greedy=False)

        # Identical policy -> exact 0 KL
        net.model.eval()
        cur_lp0, _, _ = net.model.evaluate_actions(xb, mask, a, sp, pk, pm)
        _, kl0 = anchor.kl_penalty(xb, mask, a, sp, pk, pm, cur_lp0)
        assert kl0 < 1e-6, f"Identical policy should have KL ~ 0, got {kl0}"

        # Perturb head -> KL > 0, then verify clipped Adam optimization reduces KL toward anchor
        with torch.no_grad():
            torch.manual_seed(0)
            net.model.glob_head.weight.add_(torch.randn_like(net.model.glob_head.weight) * 0.05)
            net.model.verb_head.weight.add_(torch.randn_like(net.model.verb_head.weight) * 0.05)

        cur_lp1, _, _ = net.model.evaluate_actions(xb, mask, a, sp, pk, pm)
        _, kl1 = anchor.kl_penalty(xb, mask, a, sp, pk, pm, cur_lp1)
        assert kl1 > 1e-4, f"Perturbed policy must have positive KL, got {kl1}"

        opt = torch.optim.Adam(net.model.parameters(), lr=3e-5)
        for _ in range(8):
            opt.zero_grad()
            cur_lp_step, _, _ = net.model.evaluate_actions(xb, mask, a, sp, pk, pm)
            kl_loss, _ = anchor.kl_penalty(xb, mask, a, sp, pk, pm, cur_lp_step)
            kl_loss.backward()
            torch.nn.utils.clip_grad_norm_(net.model.parameters(), 0.5)
            opt.step()

        cur_lp2, _, _ = net.model.evaluate_actions(xb, mask, a, sp, pk, pm)
        _, kl2 = anchor.kl_penalty(xb, mask, a, sp, pk, pm, cur_lp2)
        assert kl2 < kl1, f"Gradient step must reduce anchor KL ({kl1:.5f} -> {kl2:.5f})"
        print(f"PASS: test_anchor_policy_kl_and_gradients (kl: {kl0:.2e} -> {kl1:.4f} -> {kl2:.4f})")
    finally:
        env.close()


def test_dynamic_reward_shaping_collector() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, obs_size = obs_layout()
    net = build_policy(groups, dev, preset="d256", critic_type="hl_gauss", aux_heads=True, embed_from="", len_buckets=1)

    for blind_scale in (0.0, 0.5):
        env = BalatroVecEnv(
            8,
            stake=1,
            max_steps=300,
            endless_ante=8,
            reward_blind=1.0,
            reward_win=0.0,
            reward_win_log=False,
            reward_lose=0.0,
            reward_lose_partial=False,
            threads=4,
            seed_start=777,
            reorder_mask=True,
        )
        cur = TaskCurriculum(env, seed=7, stake=1, stake_only=1, start_frac=0.0)
        col = RolloutCollector(
            env,
            net,
            dev,
            cur,
            amp=False,
            seed=7,
            dynamic_reward_shaping=True,
            reward_blind=blind_scale,
            reward_win=1.0,
            reward_lose=0.0,
        )
        buf = RolloutBuffer(
            T=32,
            E=8,
            obs_dim=obs_size + len(SEL_FEATURES),
            n_actions=len(ACTIONS),
            dev=dev,
            buf_dev=dev,
            track_aux=True,
        )
        try:
            col.reset()
            stats = col.collect(buf, T=32, update=1)
            rew = buf.r.detach().cpu()
            assert torch.isfinite(rew).all()
            if blind_scale == 0.0:
                # Every step reward must be strictly 0.0 or 1.0 (never blind reward or partial score!)
                is_zero_or_one = (rew == 0.0) | (rew == 1.0)
                assert bool(is_zero_or_one.all().item()), f"Non-binary rewards found in pure P(win): {rew.unique()}"
            assert stats["games"] >= 0.0
        finally:
            env.close()
    print("PASS: test_dynamic_reward_shaping_collector")


def test_ppo_phase3_end_to_end() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, obs_size = obs_layout()
    net = build_policy(groups, dev, preset="d256", critic_type="hl_gauss", aux_heads=True, embed_from="", len_buckets=1)
    anchor = AnchorPolicy.from_model(net.model)

    cfg = RLConfig(
        name="p3_e2e_test",
        preset="d256",
        num_envs=8,
        num_steps=16,
        minibatch_size=64,
        microbatch_size=64,
        epochs=1,
        endless_ante=8,
        win_log=False,
        reward_win=1.0,
        reward_lose=0.0,
        reward_lose_partial=False,
        reward_blind=0.5,
        reward_blind_end=0.0,
        reward_blind_anneal_updates=2,
        gae_lambda=0.98,
        critic_type="hl_gauss",
        aux_heads=True,
        critic_warmup_updates=1,
        anchor_kl_coef=0.05,
        anchor_kl_end=0.0,
        anchor_kl_anneal_updates=3,
        share_ctl=True,
        bf16=(dev.type == "cuda"),
        device=str(dev),
    )

    trainer = PPOTrainer(cfg, net, dev, anchor=anchor)
    trainer.setup(obs_dim=obs_size + len(SEL_FEATURES), n_actions=len(ACTIONS), amp=(dev.type == "cuda"))

    env = BalatroVecEnv(
        cfg.num_envs,
        stake=8,
        max_steps=300,
        endless_ante=8,
        reward_blind=1.0,
        reward_win=0.0,
        reward_win_log=False,
        reward_lose=0.0,
        reward_lose_partial=False,
        threads=4,
        seed_start=404,
        reorder_mask=True,
    )
    cur = TaskCurriculum(env, seed=11, stake=8, stake_only=8, start_frac=0.0)
    col = RolloutCollector(
        env,
        net,
        dev,
        cur,
        amp=(dev.type == "cuda"),
        seed=11,
        dynamic_reward_shaping=True,
        reward_blind=cfg.reward_blind_at(0),
        reward_win=cfg.reward_win,
        reward_lose=cfg.reward_lose,
    )
    try:
        col.reset()
        # Update 1: critic warmup only -> anchor_kl_coef == 0.0
        col.set_reward_blind(cfg.reward_blind_at(0))
        trainer.begin_update(0, 0)
        col.collect(trainer.buffer, cfg.num_steps, update=1)
        m1 = trainer.update(col.last_x, update=1)
        assert m1["anchor_kl_coef"] == 0.0
        assert torch.isfinite(torch.tensor(m1["vl"]))

        # Update 2: active PPO + anchor KL
        col.set_reward_blind(cfg.reward_blind_at(1))
        trainer.begin_update(1, cfg.num_envs * cfg.num_steps)
        col.collect(trainer.buffer, cfg.num_steps, update=2)
        m2 = trainer.update(col.last_x, update=2)
        assert m2["anchor_kl_coef"] > 0.0 and "anchor_kl" in m2
        assert m2["anchor_kl"] >= 0.0

        # Updates 3..4: anchor schedule finishes -> anchor released cleanly
        for upd in (3, 4):
            col.set_reward_blind(cfg.reward_blind_at(upd - 1))
            trainer.begin_update(upd - 1, (upd - 1) * cfg.num_envs * cfg.num_steps)
            col.collect(trainer.buffer, cfg.num_steps, update=upd)
            m_end = trainer.update(col.last_x, update=upd)
        assert trainer.anchor is None and m_end["anchor_kl_coef"] == 0.0
        print(f"PASS: test_ppo_phase3_end_to_end (u2 anchor_kl={m2['anchor_kl']:.5f}, released by u4)")
    finally:
        env.close()


def test_ppo_rust_mask_log_prob_entropy_and_grads() -> None:
    """Verifies act() == evaluate_actions() log-prob & entropy under both use_rust=True and fallback."""
    from training.models import hand_select as HS

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, obs_size = obs_layout()
    if "play_masks" not in {g[0] for g in groups}:
        print("SKIP: test_ppo_rust_mask_log_prob_entropy_and_grads (wheel lacks play_masks)")
        return

    net = build_policy(groups, dev, preset="d256", critic_type="hl_gauss", aux_heads=True, embed_from="", len_buckets=1)
    env = BalatroVecEnv(4, stake=1, max_steps=200, threads=2, seed_start=303, reorder_mask=True)
    try:
        o, info = env.reset()
        # Advance to SelectingHand for all 4 envs
        for _ in range(5):
            acts = np.array(
                [0 if info["action_mask"][i, 0] else int(np.flatnonzero(info["action_mask"][i])[0]) for i in range(4)],
                dtype=np.int32,
            )
            in_c = (info["action_mask"][:, 0] > 0) | (info["action_mask"][:, 1] > 0)
            if in_c.all():
                break
            o, _, _, _, info = env.step(acts, np.full((4, 5), -1, dtype=np.int32))
        x = torch.cat([torch.from_numpy(env.obs_buffer).to(dev), torch.from_numpy(o["selection"]).to(dev)], dim=1)
        mask = torch.from_numpy(info["action_mask"]).to(dev)
        spec_t = torch.from_numpy(info["sel_spec"]).to(dev).long()
        hctx_np = info["hand_ctx"]
        hctx_t = torch.from_numpy(hctx_np).to(dev)

        net.model.eval()
        # 1. Test greedy (gate_z == 0.0 -> use_rust=True) AND stochastic mix
        a_g, lp_g, _, pk_g, sp_g, pm_g = net.model.act(x, mask, spec_t, hctx_t, hctx_np, greedy=True)
        ev_lp_g, _, ev_ent_g = net.model.evaluate_actions(x, mask, a_g, sp_g, pk_g, pm_g)
        assert float((lp_g - ev_lp_g).abs().max().item()) < 1e-5, f"log_prob mismatch: {lp_g} vs {ev_lp_g}"

        # 2. Sample multiple times so both use_rust=True and use_rust=False trajectories are verified
        seen_true = seen_false = False
        for _ in range(16):
            a_s, lp_s, _, pk_s, sp_s, pm_s = net.model.act(x, mask, spec_t, hctx_t, hctx_np, greedy=False)
            ev_lp_s, _, ev_ent_s = net.model.evaluate_actions(x, mask, a_s, sp_s, pk_s, pm_s)
            assert float((lp_s - ev_lp_s).abs().max().item()) < 1e-5
            assert torch.isfinite(ev_ent_s) and ev_ent_s.item() > 0.0
            used_mask = (pm_s[:, 0].long() & HS.RUST_MASK_BIT) != 0
            seen_true |= bool(used_mask.any().item())
            seen_false |= bool((~used_mask).any().item())
        assert seen_true and seen_false, f"Expected both gate outcomes, got true={seen_true} false={seen_false}"

        # 3. Verify AnchorPolicy KL starts ~0 and gradients flow cleanly into rust_mask
        anch = AnchorPolicy.from_model(net.model)
        net.model.train()
        kl0_l, kl0_v = anch.kl_penalty(x, mask, a_g, sp_g, pk_g, pm_g, ev_lp_g.detach())
        assert kl0_v < 1e-6

        opt = torch.optim.Adam(net.model.parameters(), lr=1e-3)
        for _ in range(3):
            opt.zero_grad()
            cur_lp, _, cur_ent = net.model.evaluate_actions(x, mask, a_g, sp_g, pk_g, pm_g)
            kl_l, _ = anch.kl_penalty(x, mask, a_g, sp_g, pk_g, pm_g, cur_lp)
            loss = -cur_lp.mean() + 0.1 * kl_l - 0.01 * cur_ent
            loss.backward()
            opt.step()
        assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in net.model.rust_mask.parameters())
        print("PASS: test_ppo_rust_mask_log_prob_entropy_and_grads")
    finally:
        env.close()


def test_stage_b_entropy_anneal_reorder_exclusion_and_skip_unblock() -> None:
    """Verifies Stage B upgrades: ent_target annealing under share_ctl, gae_lambda=0.995, reorder entropy exclusion, & SKIP_BLIND unblock."""
    from pathlib import Path
    from training.sim.env import ACTION_INDEX, BalatroEnv

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, obs_size = obs_layout()

    # 1. CLI & ent_target_at linear schedule + gae_lambda=0.995 + start_frac=0.0
    cfg = parse_args([
        "--pwin-mode",
        "--weights", "dummy.pt",
        "--num-envs", "4",
        "--num-steps", "16",
        "--minibatch-size", "64",
        "--microbatch-size", "64",
        "--start-frac", "0.0",
        "--start-frac-end", "0.0",
        "--gae-lambda", "0.995",
        "--ent-target", "0.70",
        "--ent-target-end", "0.40",
        "--ent-target-anneal-updates", "100",
        "--ent-start", "0",
        "--ent-coef-min", "0.0001",
        "--critic-warmup-updates", "0",
        "--share-ctl",
        "--unneeded-reorder-penalty", "0.001",
        "--unblock-skip-prob", "0.10",
    ])
    assert abs(cfg.gae_lambda - 0.995) < 1e-6
    assert cfg.start_frac == 0.0 and cfg.ent_start == 0
    assert abs(cfg.ent_coef_min - 1e-4) < 1e-8
    assert abs(cfg.ent_target_at(0) - 0.70) < 1e-6
    assert abs(cfg.ent_target_at(50) - 0.55) < 1e-6
    assert abs(cfg.ent_target_at(100) - 0.40) < 1e-6
    assert abs(cfg.unneeded_reorder_penalty - 0.001) < 1e-6
    assert abs(cfg.unblock_skip_prob - 0.10) < 1e-6

    # 2. ent_target controller updates cleanly even when share_ctl=True, share_ent_ctl=False
    net = build_policy(groups, dev, preset="d256", critic_type="hl_gauss", aux_heads=True, embed_from="", len_buckets=1)
    trainer = PPOTrainer(cfg, net, dev)
    trainer.setup(obs_dim=obs_size + len(SEL_FEATURES), n_actions=len(ACTIONS), amp=(dev.type == "cuda"))
    env = BalatroVecEnv(4, stake=8, max_steps=200, endless_ante=8, threads=2, seed_start=515, reorder_mask=True)
    cur = TaskCurriculum(env, seed=5, stake=8, stake_only=8, start_frac=0.0)
    col = RolloutCollector(env, net, dev, cur, amp=(dev.type == "cuda"), seed=5, unneeded_reorder_penalty=0.001)
    try:
        col.reset()
        c0 = float(trainer.state["ent_ctl"]["coef"])
        col.collect(trainer.buffer, cfg.num_steps, update=1)
        m = trainer.update(col.last_x, update=1)
        c1 = float(trainer.state["ent_ctl"]["coef"])
        assert "ent_target" in m and abs(m["ent_target"] - 0.70) < 1e-6
        assert c1 != c0 and c1 >= cfg.ent_coef_min, f"ent_ctl did not adapt under share_ctl=False/True: {c0} -> {c1}"
        # With high random-init entropy > 0.70, ent_coef should decrease immediately!
        if m["ent"] > 0.70:
            assert c1 < c0, f"Expected ent_coef drop when ent={m['ent']:.3f} > 0.70 ({c0} -> {c1})"
    finally:
        env.close()

    # 3. Verify REORDER_JOKERS entropy exclusion + Rust identity reorder_unneeded==1
    ro_aid = ACTION_INDEX["REORDER_JOKERS"]
    mask_ro = torch.zeros(2, len(ACTIONS), dtype=torch.bool, device=dev)
    mask_ro[:, ACTION_INDEX["SELECT_BLIND"]] = True
    mask_ro[0, ro_aid] = True  # row 0 has SELECT_BLIND + REORDER_JOKERS, row 1 has SELECT_BLIND only
    logits_ro = torch.zeros(2, len(ACTIONS), device=dev)
    ro_h = torch.zeros(2, net.model.d, device=dev)
    with torch.no_grad():
        lp_all, ent_ex = net.model.action_dist(logits_ro, ro_h, mask_ro)
    assert float((ent_ex - 0.0).abs().max().item()) < 1e-6, f"Expected 0 non-reorder entropy when only 1 non-ro action, got {ent_ex}"
    assert abs(float(lp_all[0, ro_aid].exp().item()) - 0.5) < 1e-5

    # 4. unblock_skip_blind smoke test on real checkpoint (greedy unchanged at step 0, stochastic samples SKIP_BLIND > 0%)
    ckpt_v2 = Path("training/weights/exit_phase4_exit_v2/best.pt")
    if ckpt_v2.exists():
        net_u = build_policy(groups, dev, weights=ckpt_v2, critic_type="hl_gauss", aux_heads=True, len_buckets=1)
        net_u.model.eval()
        e_bs = BalatroEnv(stake=8, reorder_mask=True, obs_hide_face_down=True)
        o_bs, inf_bs = e_bs.reset(seed=123)
        try:
            x_bs = torch.cat([torch.from_numpy(e_bs.obs_buffer).to(dev), torch.from_numpy(o_bs["selection"]).to(dev)], dim=0)[None, :].repeat(128, 1)
            m_bs = torch.from_numpy(inf_bs["action_mask"]).to(dev)[None, :].repeat(128, 1)
            sp_bs = torch.from_numpy(inf_bs["sel_spec"]).to(dev).long()[None, :, :].repeat(128, 1, 1)
            hc_np = np.repeat(inf_bs["hand_ctx"][None, :], 128, axis=0)
            hc_bs = torch.from_numpy(hc_np).to(dev)
            ag_before, _, _, _, _, _ = net_u.model.act(x_bs[:1], m_bs[:1], sp_bs[:1], hc_bs[:1], hc_np[:1], greedy=True)
            unblock_skip_blind(net_u.model, 0.10)
            ag_after, _, _, _, _, _ = net_u.model.act(x_bs[:1], m_bs[:1], sp_bs[:1], hc_bs[:1], hc_np[:1], greedy=True)
            assert int(ag_before.item()) == int(ag_after.item()), "unblock_skip_blind altered greedy step-0 choice!"
            as_after, _, _, _, _, _ = net_u.model.act(x_bs, m_bs, sp_bs, hc_bs, hc_np, greedy=False)
            skip_rate = float((as_after == ACTION_INDEX["SKIP_BLIND"]).float().mean().item())
            assert skip_rate > 0.02, f"Expected SKIP_BLIND sampling ~10% after unblock, got {skip_rate:.2%}"
            print(f"PASS: test_stage_b_entropy_anneal_reorder_exclusion_and_skip_unblock (skip_sample={skip_rate:.1%})")
        finally:
            e_bs.close()
    else:
        print("PASS: test_stage_b_entropy_anneal_reorder_exclusion_and_skip_unblock")


def test_shop_preview_lr_mult_and_universal_toggle_cost() -> None:
    """Verifies `--shop-preview-lr-mult` param-group LR scaling and universal `--toggle-cost` penalty."""
    from training.sim.env import ACTION_INDEX

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, obs_size = obs_layout()
    cfg = parse_args([
        "--pwin-mode",
        "--weights", "dummy.pt",
        "--lr", "1.5e-5",
        "--lr-floor", "8e-6",
        "--shop-preview-lr-mult", "20.0",
        "--toggle-cost", "0.002",
        "--num-envs", "4",
        "--num-steps", "8",
    ])
    assert abs(cfg.shop_preview_lr_mult - 20.0) < 1e-6
    assert abs(cfg.toggle_cost - 0.002) < 1e-8

    net = build_policy(groups, dev, preset="d256", critic_type="hl_gauss", aux_heads=True, embed_from="", len_buckets=1)
    assert net.model.shop_preview is not None
    trainer = PPOTrainer(cfg, net, dev)
    lr_base = trainer.begin_update(0, 0)
    sp_lrs = [gp["lr"] for gp in trainer.opt.param_groups if all(id(p) in trainer.shop_pv_ids for p in gp["params"])]
    other_lrs = [gp["lr"] for gp in trainer.opt.param_groups if not any(id(p) in trainer.shop_pv_ids for p in gp["params"])]
    assert len(sp_lrs) == 1 and abs(sp_lrs[0] - lr_base * 20.0) < 1e-10, f"Bad shop_preview lr: {sp_lrs} vs {lr_base * 20.0}"
    assert other_lrs and all(abs(x - lr_base) < 1e-10 for x in other_lrs), f"Trunk LR drifted: {other_lrs} vs {lr_base}"

    # Verify RolloutCollector subtracts toggle_cost on every REORDER_JOKERS step even when dynamic reward_blind=0.0
    env = BalatroVecEnv(2, stake=8, max_steps=100, endless_ante=8, threads=2, seed_start=616, reorder_mask=False)
    cur = TaskCurriculum(env, seed=6, stake=8, stake_only=8, start_frac=0.0)
    col = RolloutCollector(
        env,
        net,
        dev,
        cur,
        amp=False,
        seed=6,
        dynamic_reward_shaping=True,
        reward_blind=0.0,
        reward_win=1.0,
        reward_lose=0.0,
        toggle_cost=0.002,
    )
    buf = RolloutBuffer(T=4, E=2, obs_dim=obs_size + len(SEL_FEATURES), n_actions=len(ACTIONS), dev=dev, buf_dev=dev, track_aux=True)
    orig_act = net.model.act
    ro_id = ACTION_INDEX["REORDER_JOKERS"]
    sel_id = ACTION_INDEX["SELECT_BLIND"]

    def fake_act(x, mask, spec_t, hctx_t, hctx_np=None, **kwargs):
        a, lp, v, pk, sp, pm = orig_act(x, mask, spec_t, hctx_t, hctx_np, **kwargs)
        a_out = torch.where(mask[:, ro_id], torch.full_like(a, ro_id), torch.where(mask[:, sel_id], torch.full_like(a, sel_id), a))
        return a_out, lp, v, pk, sp, pm

    try:
        net.model.act = fake_act
        col.reset()
        col.collect(buf, T=4, update=1)
        rew = buf.r.detach().cpu()
        acts = buf.a.detach().cpu()
        ro_rows = acts == ro_id
        if ro_rows.any():
            assert torch.allclose(rew[ro_rows], torch.full_like(rew[ro_rows], -0.002), atol=1e-6)
        non_ro = ~ro_rows
        assert bool(((rew[non_ro] == 0.0) | (rew[non_ro] == 1.0)).all().item())
        print(f"PASS: test_shop_preview_lr_mult_and_universal_toggle_cost (sp_lr={sp_lrs[0]:.2e} vs base={lr_base:.2e})")
    finally:
        net.model.act = orig_act
        env.close()


if __name__ == "__main__":
    test_phase3_config_and_cli_preset()
    test_anchor_policy_kl_and_gradients()
    test_dynamic_reward_shaping_collector()
    test_ppo_rust_mask_log_prob_entropy_and_grads()
    test_stage_b_entropy_anneal_reorder_exclusion_and_skip_unblock()
    test_shop_preview_lr_mult_and_universal_toggle_cost()
    test_ppo_phase3_end_to_end()
    print("ALL PHASE 3 TESTS PASSED!")
