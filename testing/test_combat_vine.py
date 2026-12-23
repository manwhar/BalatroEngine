"""Pure-CPU unit tests for Step 4B blind-level CombatVine CRN search & training loss."""
from __future__ import annotations

import numpy as np
import torch

from training.models.io import build_policy
from training.reinforcement.combat_vine import (
    CombatVineConfig,
    _DISCARD_ID,
    _PLAY_ID,
    build_combat_candidates,
    canon_picks_key,
    combat_vine_loss,
    evaluate_combat_probes_crn,
    paired_crn_select,
)
from training.sim.env import ACTIONS, BalatroEnv, BalatroVecEnv, obs_layout


def _advance_to_selecting_hand(env: BalatroEnv, seed: int = 101) -> bool:
    env.reset(seed=seed)
    select_id = ACTIONS.index("SELECT_BLIND")
    end_shop_id = ACTIONS.index("END_SHOP")
    cashout_id = ACTIONS.index("CASH_OUT")
    for _ in range(25):
        st_name, _, _, _, _, _, term = env.status()
        if term:
            return False
        if st_name == "SelectingHand":
            return True
        mask = env.action_masks()
        for preferred in (select_id, end_shop_id, cashout_id):
            if bool(mask[preferred]):
                env.step((preferred, ()))
                break
        else:
            legal = np.flatnonzero(mask)
            if len(legal) == 0:
                return False
            env.step((int(legal[0]), ()))
    return False


def test_canon_picks_key_and_paired_crn_select() -> None:
    # DISCARD is permutation-invariant & strips -1 pads
    assert canon_picks_key(_DISCARD_ID, [4, 1, -1, 2, -1]) == canon_picks_key(_DISCARD_ID, [1, 2, 4, -1, -1])
    # PLAY preserves trigger order & strips -1 pads
    assert canon_picks_key(_PLAY_ID, [0, 3, -1, -1, -1]) != canon_picks_key(_PLAY_ID, [3, 0, -1, -1, -1])
    assert canon_picks_key(_PLAY_ID, [0, 3, -1, -1, -1]) == canon_picks_key(_PLAY_ID, [0, 3])

    # High-variance noisy mean should be rejected by SE gate
    noisy = np.array(
        [
            [0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50, 0.50],
            [0.95, 0.15, 0.95, 0.15, 0.95, 0.15, 0.95, 0.15],  # mean=0.55 (+0.05), SE=0.15 -> ratio 0.33 < 1.5
        ],
        dtype=np.float32,
    )
    idx_n, _, m_n, se_n, ov_n = paired_crn_select(noisy, min_margin=0.02, se_mult=1.5)
    assert idx_n == 0 and not ov_n and m_n > 0.04 and se_n > 0.10

    # Consistent paired advantage clears SE gate
    clean = np.array(
        [
            [0.20, 0.30, 0.10, 0.40, 0.25, 0.35, 0.15, 0.30],
            [0.28, 0.38, 0.18, 0.48, 0.33, 0.42, 0.24, 0.38],  # exact paired +0.08 mean with tiny variance
        ],
        dtype=np.float32,
    )
    idx_c, q_c, m_c, se_c, ov_c = paired_crn_select(clean, min_margin=0.02, se_mult=1.5)
    assert idx_c == 1 and ov_c and abs(m_c - 0.08) < 1e-4 and se_c < 0.01
    print(f"PASS: test_canon_picks_key_and_paired_crn_select (se_clean={se_c:.5f})")


def test_combat_vine_end_to_end_cpu() -> None:
    dev = torch.device("cpu")
    groups, _ = obs_layout()
    net = build_policy(groups, dev, preset="d256", critic_type="hl_gauss_pwin", aux_heads=True, aux_version=2, embed_from="", len_buckets=1)
    model = net.model

    envs: list[BalatroEnv] = []
    meta: list[tuple[int, int, str]] = []
    for seed in (101, 202, 303):
        env = BalatroEnv(deck="b_black", stake=8, reorder_mask=True)
        if _advance_to_selecting_hand(env, seed=seed):
            _, ante, _, _, _, _, _ = env.status()
            envs.append(env)
            meta.append((seed, int(ante), "b_black"))
        else:
            env.close()

    assert len(envs) >= 2, "Failed to reach SelectingHand on test seeds"
    cfg = CombatVineConfig(max_ante=4, k_worlds=4, max_arms=4, n_stoch=2, include_solver=True, min_margin=0.001, se_mult=0.1)

    branch_vec = BalatroVecEnv(
        32, deck="b_black", stake=8, max_steps=2000, endless_ante=8, threads=4, seed_start=777, reorder_mask=True, obs_hide_face_down=True
    )
    try:
        probes = evaluate_combat_probes_crn(envs, meta, net, dev, branch_vec=branch_vec, cfg=cfg, rng=np.random.default_rng(11), amp=False)
    finally:
        for e in envs:
            e.close()
        branch_vec.close()

    assert len(probes) >= 1, "Expected at least one evaluated CombatProbeResult"
    for p in probes:
        assert p.arm_returns.shape[0] >= 2 and p.arm_returns.shape[1] == 4
        assert np.all(np.isfinite(p.arm_returns))

    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    opt.zero_grad()
    loss, stats = combat_vine_loss(model, net, probes, dev, override_only=False, amp=False)
    assert torch.isfinite(loss) and loss.requires_grad
    loss.backward()
    has_pick_grad = any(
        p.grad is not None and float(p.grad.abs().sum().item()) > 0.0
        for n, p in model.named_parameters()
        if any(k in n for k in ("pick", "sel_verb", "discard_enc", "tactical"))
    )
    assert has_pick_grad, "Expected non-zero gradient on SelectingHand pick/verb/discard heads"
    print(f"PASS: test_combat_vine_end_to_end_cpu (probes={len(probes)}, loss={float(loss.item()):.3f}, dpo={stats['dpo_loss']:.3f}, acc={stats['dpo_acc']:.1%})")


if __name__ == "__main__":
    test_canon_picks_key_and_paired_crn_select()
    test_combat_vine_end_to_end_cpu()
    print("ALL COMBAT VINE CPU TESTS PASSED!")
