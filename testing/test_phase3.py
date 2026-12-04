"""Rigorous validation suite for Phase 3 (`P(win)` Objective & Transition Guardrails):
- `RLConfig` reward/anchor schedules & `--pwin-mode` CLI preset + explicit overrides
- `AnchorPolicy` zero-KL identity, positive divergence KL, and gradient descent toward anchor
- `RolloutCollector` dynamic `reward_blind` annealing & strict 0/1 episode returns (`endless_ante=8`)
- End-to-end `PPOTrainer` updates with `hl_gauss + aux_heads + gae_lambda=0.98 + AnchorPolicy`
"""

from __future__ import annotations

import torch

from training.models.io import build_policy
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

        opt = torch.optim.Adam(net.model.parameters(), lr=1e-4)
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


if __name__ == "__main__":
    test_phase3_config_and_cli_preset()
    test_anchor_policy_kl_and_gradients()
    test_dynamic_reward_shaping_collector()
    test_ppo_phase3_end_to_end()
    print("ALL PHASE 3 TESTS PASSED!")
