"""Rigorous validation suite for Phase 1:
- `deck_stats` (2x103) + `macro_ctx` (1x24) Rust observation layout (`OBS_SIZE == 8512`)
- Zero-disruption checkpoint migration (`8282 scalar` -> `8512 hl_gauss + aux_heads`)
- `HLGaussValueHead` & `AuxiliaryHeads` math and gradient convergence
- Unbiased bootstrapped `RolloutBuffer` auxiliary targets
- All-stakes evaluation (`evaluate_all_stakes`)
"""

from __future__ import annotations

import numpy as np
import torch

from training.models.critic import AuxiliaryHeads, HLGaussValueHead, symexp
from training.models.io import build_policy
from training.models.layers import symlog
from training.reinforcement.eval import evaluate_all_stakes
from training.reinforcement.rollout import RolloutBuffer
from training.sim.env import BalatroEnv, BalatroVecEnv, DECKS, obs_layout


def test_obs_layout_and_macro_features() -> None:
    groups, obs_size = obs_layout()
    assert obs_size >= 8512, f"Expected OBS_SIZE>=8512, got {obs_size}"
    gmap = {name: (off, r, c) for name, off, r, c in groups}
    assert gmap["round_ctx"][0] + gmap["round_ctx"][2] == 8282, "Original 18 group offsets shifted!"
    assert gmap["deck_stats"] == (8282, 2, 103)
    assert gmap["macro_ctx"] == (8488, 1, 24)

    # Verify White vs Blue vs Gold stake flags & deck_stats counts
    for stake, exp_flags in [
        (1, (0.0, 0.0, 0.0, 0.0)),  # White
        (2, (1.0, 0.0, 0.0, 0.0)),  # Red
        (4, (1.0, 1.0, 0.0, 0.0)),  # Black
        (7, (1.0, 1.0, 1.0, 0.0)),  # Orange
        (8, (1.0, 1.0, 1.0, 1.0)),  # Gold
    ]:
        env = BalatroEnv(deck="b_red", stake=stake, reorder_mask=True, obs_hide_face_down=True)
        o, _ = env.reset(seed=42)
        ds = o["deck_stats"]
        mc = o["macro_ctx"]
        assert ds.shape == (2, 103)
        assert ds[0, 0] == 52.0, f"Full deck should have 52 cards, got {ds[0, 0]}"
        assert ds[0, 102] == 12.0, f"Standard deck should have 12 face cards, got {ds[0, 102]}"
        assert tuple(mc[:4].tolist()) == exp_flags, f"Stake {stake} flags mismatch: {mc[:4]}"
        assert np.isfinite(env.obs_buffer).all()
        env.close()

    # Check zero NaN/Inf across 15 random Gold Stake games
    vec = BalatroVecEnv(15, stake=8, max_steps=400, threads=8, seed_start=12345, reorder_mask=True)
    for i, dk in enumerate(DECKS):
        vec.set_deck(i, dk, 8)
    _, info = vec.reset()
    rng = np.random.default_rng(7)
    try:
        for _ in range(40):
            assert np.isfinite(vec.obs_buffer).all(), "Non-finite obs encountered!"
            mask = info["action_mask"]
            acts = np.array([int(rng.choice(np.flatnonzero(m))) for m in mask], dtype=np.int32)
            pks = np.full((15, 5), -1, dtype=np.int32)
            _, _, _, _, info = vec.step(acts, pks)
    finally:
        vec.close()
    print("PASS: test_obs_layout_and_macro_features")


def test_hl_gauss_and_aux_heads() -> None:
    torch.manual_seed(0)
    # symlog / symexp roundtrip
    vals = torch.tensor([-1.5, 0.0, 0.5, 1.0, 12.5, 35.0, 60.0])
    assert torch.allclose(symexp(symlog(vals)), vals, atol=1e-4)

    head = HLGaussValueHead(d=64)
    # Check target_probs sums to 1 and recovers expected value closely across [0, 50]
    t = torch.tensor([0.0, 0.5, 1.0, 5.0, 18.0, 35.0, 50.0])
    probs = head.target_probs(t)
    assert torch.allclose(probs.sum(dim=-1), torch.ones_like(t), atol=1e-5)
    recovered = (probs * head.bin_values).sum(dim=-1)
    assert (recovered - t).abs().max().item() < 0.75, f"HL-Gauss bin recovery drift too large: {recovered} vs {t}"

    # Verify optimization convergence on synthetic targets
    opt = torch.optim.Adam(head.parameters(), lr=1e-2)
    x = torch.randn(32, 64)
    y = torch.linspace(0.0, 30.0, 32)
    loss0 = head.loss(head.forward_logits(x), y).item()
    for _ in range(40):
        opt.zero_grad()
        loss = head.loss(head.forward_logits(x), y)
        loss.backward()
        opt.step()
    loss1 = head.loss(head.forward_logits(x), y).item()
    assert loss1 < loss0 * 0.5, f"HLGauss did not converge: {loss0:.3f} -> {loss1:.3f}"

    # Auxiliary heads
    aux = AuxiliaryHeads(d=64)
    preds = aux(x)
    aloss, metrics = aux.loss(
        preds,
        ret_win=(y > 15.0).float(),
        ret_ante=(y > 5.0).float(),
        ret_dlr=symlog(y),
        dlr_mask=torch.ones(32),
    )
    assert torch.isfinite(aloss)
    assert 0.0 <= metrics["p_win_mean"] <= 1.0
    print(f"PASS: test_hl_gauss_and_aux_heads (loss {loss0:.3f} -> {loss1:.3f})")


def test_zero_disruption_checkpoint_migration() -> None:
    """Loading an 8282-dim scalar checkpoint into a Phase 1/2 hl_gauss+aux Policy must preserve
    step-0 policy action logits bit-for-bit (< 1e-5)."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups_new, obs_size_new = obs_layout()
    groups_old = [g for g in groups_new if g[0] not in ("deck_stats", "macro_ctx", "play_preview", "tactical_ctx")]
    obs_size_old = sum(r * c for _, _, r, c in groups_old)
    assert obs_size_old == 8282 and obs_size_new >= 8512

    ckpt = "training/weights/rl_rl_run1/best.pt"
    net_old = build_policy(groups_old, dev, weights=ckpt, critic_type="scalar", aux_heads=False)
    net_new = build_policy(groups_new, dev, weights=ckpt, critic_type="hl_gauss", aux_heads=True)
    net_old.model.eval()
    net_new.model.eval()

    vec = BalatroVecEnv(8, stake=8, threads=4, seed_start=555, reorder_mask=True)
    o, info = vec.reset()
    try:
        raw_new = torch.from_numpy(vec.obs_buffer).to(dev)
        sel = torch.from_numpy(o["selection"]).to(dev)
        x_new = torch.cat([raw_new, sel], dim=1)
        x_old = torch.cat([raw_new[:, :8282], sel], dim=1)
        with torch.no_grad():
            lg_old, _ = net_old.model(x_old, extra=False)
            lg_new, v_new = net_new.model(x_new, extra=False)
        max_diff = float((lg_old - lg_new).abs().max().item())
        assert max_diff < 1e-5, f"Step-0 policy logits drifted on migration! max_diff={max_diff}"
        assert torch.isfinite(v_new).all()
        print(f"PASS: test_zero_disruption_checkpoint_migration (max_logit_diff={max_diff:.2e})")
    finally:
        vec.close()


def test_rollout_buffer_bootstrapped_aux() -> None:
    dev = torch.device("cpu")
    buf = RolloutBuffer(T=6, E=2, obs_dim=10, n_actions=4, dev=dev, buf_dev=dev, track_aux=True)
    # Env 0: wins at t=3 (terminates); Env 1: unfinished at t=5 (bootstraps p_win=0.4, p_ante=0.7)
    for t in range(6):
        done = np.array([t == 3, False], dtype=bool)
        won = np.array([t == 3, False], dtype=bool)
        ante_up = np.array([t == 1 or t == 3, t == 2], dtype=bool)
        dlr = np.array([float(t), float(t + 1)], dtype=np.float32)
        buf.store_outcome(t, np.zeros(2, dtype=np.float32), done)
        buf.store_aux(t, won, done | won, ante_up, done | ante_up, dlr)
    last_aux = (torch.tensor([0.2, 0.4]), torch.tensor([0.3, 0.7]), torch.zeros(2))
    b = buf.gae(torch.zeros(2), gamma=1.0, lam=0.95, last_aux=last_aux)
    rw = b.ret_win.reshape(6, 2)
    ra = b.ret_ante.reshape(6, 2)
    # Env 0 steps 0..3 all led to the t=3 win -> ret_win == 1.0; steps 4..5 bootstrap 0.2
    assert torch.allclose(rw[:4, 0], torch.ones(4))
    assert torch.allclose(rw[4:, 0], torch.full((2,), 0.2))
    # Env 1 never finished -> every step bootstraps 0.4 cleanly
    assert torch.allclose(rw[:, 1], torch.full((6,), 0.4))
    # Env 1 beat ante at t=2 -> steps 0..2 get 1.0, steps 3..5 bootstrap 0.7
    assert torch.allclose(ra[:3, 1], torch.ones(3))
    assert torch.allclose(ra[3:, 1], torch.full((3,), 0.7))
    print("PASS: test_rollout_buffer_bootstrapped_aux")


def test_all_stakes_eval_smoke() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups, _ = obs_layout()
    net = build_policy(groups, dev, weights="training/weights/rl_rl_run1/best.pt", len_buckets=4)
    ares = evaluate_all_stakes(net, dev, episodes_per_stake=15, threads=8, seed=200_000, reorder_mask=True)
    assert ares["total_games"] == 120
    assert set(ares["by_stake"].keys()) == {"White", "Red", "Green", "Black", "Blue", "Purple", "Orange", "Gold"}
    print(
        f"PASS: test_all_stakes_eval_smoke (overall={ares['overall_win']:.1%}, "
        f"White={ares['by_stake']['White']['win_rate']:.1%}, Gold={ares['by_stake']['Gold']['win_rate']:.1%})"
    )


if __name__ == "__main__":
    test_obs_layout_and_macro_features()
    test_hl_gauss_and_aux_heads()
    test_zero_disruption_checkpoint_migration()
    test_rollout_buffer_bootstrapped_aux()
    test_all_stakes_eval_smoke()
    print("ALL PHASE 1 TESTS PASSED!")
