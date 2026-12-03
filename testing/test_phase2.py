"""Rigorous validation suite for Phase 2 (Neuro-Symbolic Tactical Layer):
- `TacticalEncoder` standalone shapes, exact step-0 zero preservation, and gradient flow
- Zero-disruption checkpoint migration (`8282 scalar` -> `8640 hl_gauss + aux_heads + tactical`)
- Isolated Rust wheel end-to-end verification (`OBS_SIZE == 8640`, `play_preview`, `tactical_ctx`, throughput)
  without overwriting `site-packages/antezero_sim` while live training runs.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import torch

from training.models.io import build_policy
from training.models.tactical import TacticalEncoder
from training.sim.env import ACTIONS, HS_CTX, SEL_FEATURES, obs_layout


def _groups_8640():
    """Returns canonical 22-group Phase 2 observation layout (OBS_SIZE = 8640)."""
    base_groups, _ = obs_layout()
    groups = [g for g in base_groups if g[0] not in ("play_preview", "tactical_ctx")]
    off = sum(r * c for _, _, r, c in groups)
    if not any(g[0] == "deck_stats" for g in groups):
        groups.append(("deck_stats", off, 2, 103))
        off += 2 * 103
    if not any(g[0] == "macro_ctx" for g in groups):
        groups.append(("macro_ctx", off, 1, 24))
        off += 24
    groups.append(("play_preview", off, 12, 8))
    off += 12 * 8
    groups.append(("tactical_ctx", off, 1, 32))
    off += 32
    assert off == 8640, f"Expected 8640, got {off}"
    return groups


def test_tactical_encoder_standalone() -> None:
    torch.manual_seed(0)
    B, d = 6, 64
    tac = TacticalEncoder(d=d, actions=ACTIONS)
    pp = torch.randn(B, 12, 8)
    tc = torch.randn(B, 32)
    base_logits = torch.randn(B, len(ACTIONS), requires_grad=True)

    # Exact zero preservation at init
    gf0 = tac.global_features(pp, tc)
    hb0 = tac.hand_token_bias(tc)
    lg0 = tac.apply_action_bias(base_logits, pp, tc)
    assert gf0.shape == (B, 2 * d) and torch.equal(gf0, torch.zeros_like(gf0))
    assert hb0.shape == (B, 24, d) and torch.equal(hb0, torch.zeros_like(hb0))
    assert lg0.shape == base_logits.shape and torch.equal(lg0, base_logits)

    # Non-zero gradients into every sub-head after backward
    loss = (gf0.pow(2).sum() + hb0.pow(2).sum() + lg0.pow(2).sum())
    # Verify non-zero input induces non-zero weight grads (even when weight==0)
    loss = (gf0 * torch.randn_like(gf0)).sum() + (hb0 * torch.randn_like(hb0)).sum() + (lg0 * torch.randn_like(lg0)).sum()
    loss.backward()
    for name, p in tac.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad for {name}"
        assert p.grad.abs().sum().item() > 0.0, f"Zero grad for {name}"
    print("PASS: test_tactical_encoder_standalone")


def test_zero_disruption_migration_8640() -> None:
    """Migrating an 8282-dim scalar checkpoint into 8640-dim Phase 2 Policy must preserve
    step-0 policy logits & pick-head logits bit-for-bit (< 1e-5)."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups_8640 = _groups_8640()
    groups_8282 = [g for g in groups_8640 if g[0] not in ("deck_stats", "macro_ctx", "play_preview", "tactical_ctx")]
    assert sum(r * c for _, _, r, c in groups_8282) == 8282

    ckpt = "training/weights/rl_rl_run1/best.pt"
    net_old = build_policy(groups_8282, dev, weights=ckpt, critic_type="scalar", aux_heads=False, len_buckets=1)
    net_new = build_policy(groups_8640, dev, weights=ckpt, critic_type="hl_gauss", aux_heads=True, len_buckets=1)
    net_old.model.eval()
    net_new.model.eval()

    # Build a synthetic realistic batch (present flags set on 8 hand cards, 2 jokers, 10 deck cards)
    torch.manual_seed(7)
    B = 4
    obs_new = torch.zeros(B, 8640, device=dev)
    gmap = {name: (off, r, c) for name, off, r, c in groups_8640}
    obs_new[:, :8282] = torch.rand(B, 8282, device=dev) * 0.1
    # Zero out card presence and set exact integer card slots cleanly so embeddings stay in-bounds
    for grp, count in [("hand", 8), ("jokers", 2), ("deck", 10)]:
        off, r, c = gmap[grp]
        blk = obs_new[:, off : off + r * c].view(B, r, c)
        blk.zero_()
        blk[:, :count, 0] = 1.0
        blk[:, :count, 1] = 2.0
        blk[:, :count, 2] = 10.0
        blk[:, :count, 3] = 2.0
    # Clear tag/blind indices to valid bounds
    for grp in ("tags", "blind_tags", "scalars"):
        off, r, c = gmap[grp]
        obs_new[:, off : off + r * c].zero_()
    obs_new[:, 8282:] = torch.randn(B, 8640 - 8282, device=dev) * 2.0

    sel = torch.zeros(B, len(SEL_FEATURES), device=dev)
    sel[:, 7] = 300.0
    x_new = torch.cat([obs_new, sel], dim=1)
    x_old = torch.cat([obs_new[:, :8282], sel], dim=1)

    with torch.no_grad():
        lg_old, _, hand_old, sel_old, _, _ = net_old.model(x_old, extra=True)
        lg_new, v_new, hand_new, sel_new, _, _ = net_new.model(x_new, extra=True)

    max_logit_diff = float((lg_old - lg_new).abs().max().item())
    max_hand_diff = float((hand_old - hand_new).abs().max().item())
    assert max_logit_diff < 1e-5, f"Logit drift on 8282->8640 migration: {max_logit_diff}"
    assert max_hand_diff < 1e-5, f"Hand token drift on 8282->8640 migration: {max_hand_diff}"
    assert torch.isfinite(v_new).all()

    # Check backward pass flows into tactical encoder parameters
    net_new.model.train()
    lg_tr, v_tr = net_new.model(x_new, extra=False)
    (lg_tr[:, 0].sum() + lg_tr[:, 140].sum() + v_tr.sum()).backward()
    for pname, param in net_new.model.tactical.named_parameters():
        assert param.grad is not None and torch.isfinite(param.grad).all(), f"Missing/NaN grad on {pname}"
    print(f"PASS: test_zero_disruption_migration_8640 (max_logit_diff={max_logit_diff:.2e}, max_hand_diff={max_hand_diff:.2e})")


_WHEEL_SUBPROCESS_CODE = r"""
import time
import numpy as np
import antezero_sim

groups, obs_size = antezero_sim.balatro_obs_layout()
assert obs_size == 8640, f"Expected wheel OBS_SIZE=8640, got {obs_size}"
gmap = {name: (off, r, c) for name, off, r, c in groups}
assert gmap["play_preview"] == (8512, 12, 8), gmap["play_preview"]
assert gmap["tactical_ctx"] == (8608, 1, 32), gmap["tactical_ctx"]

from training.sim.env import BalatroVecEnv, DECKS

n_envs = 30
vec = BalatroVecEnv(n_envs, stake=8, max_steps=600, threads=8, seed_start=999, reorder_mask=True)
for i in range(n_envs):
    vec.set_deck(i, DECKS[i % len(DECKS)], 1 if i < 15 else 8)
_, info = vec.reset()
rng = np.random.default_rng(123)

combat_seen = 0
non_combat_seen = 0
t0 = time.perf_counter()
n_steps = 40
try:
    for _ in range(n_steps):
        buf = vec.obs_buffer
        assert buf.shape == (n_envs, 8640)
        assert np.isfinite(buf).all(), "Non-finite obs encountered in wheel test!"

        pp = buf[:, 8512:8608].reshape(n_envs, 12, 8)
        tc = buf[:, 8608:8640]
        mask = info["action_mask"]
        in_combat = (mask[:, 0] > 0) | (mask[:, 1] > 0)

        for i in range(n_envs):
            if in_combat[i]:
                combat_seen += 1
                assert (pp[i, :, 0] > 0).any(), f"Env {i} in combat had no legal play_preview rows"
                bits = int((tc[i, 8:] == 1.0).sum())
                assert 1 <= bits <= 5, f"Env {i} bad best_play_card_mask count: {bits}"
                assert 0.0 <= tc[i, 0] <= 1.0
                if tc[i, 0] == 1.0:
                    assert tc[i, 1] >= 1.0 - 1e-6, f"Lethal ratio < 1: {tc[i, 1]}"
            else:
                non_combat_seen += 1
                assert np.all(pp[i] == 0.0) and np.all(tc[i] == 0.0), f"Non-combat env {i} had non-zero preview"

        acts = np.array([int(rng.choice(np.flatnonzero(m))) for m in mask], dtype=np.int32)
        pks = np.full((n_envs, 5), -1, dtype=np.int32)
        _, _, _, _, info = vec.step(acts, pks)
    elapsed = time.perf_counter() - t0
    us_per_step = (elapsed * 1e6) / (n_steps * n_envs)
finally:
    vec.close()

assert combat_seen > 0 and non_combat_seen > 0, f"combat={combat_seen}, non_combat={non_combat_seen}"
print(f"WHEEL_OK obs=8640 combat={combat_seen} non_combat={non_combat_seen} us_per_env_step={us_per_step:.1f}")
"""


def test_end_to_end_wheel_and_throughput() -> None:
    wheels_dir = Path("training/reinforcement/antezero_sim_rs/target/wheels")
    wheels = sorted(wheels_dir.glob("antezero_sim-*.whl"), key=lambda p: p.stat().st_mtime, reverse=True)
    assert wheels, f"No built wheel found in {wheels_dir}; run `maturin build --release` first."
    whl = wheels[0]

    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(whl, "r") as zf:
            zf.extractall(tmp)
        env = dict(os.environ)
        repo_root = str(Path.cwd())
        env["PYTHONPATH"] = os.pathsep.join([tmp, repo_root])
        proc = subprocess.run(
            [sys.executable, "-c", _WHEEL_SUBPROCESS_CODE],
            cwd=tmp,
            env=env,
            capture_output=True,
            text=True,
        )
        if proc.returncode != 0:
            raise AssertionError(
                f"Isolated wheel subprocess failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
            )
        line = proc.stdout.strip().splitlines()[-1]
        print(f"PASS: test_end_to_end_wheel_and_throughput ({line})")


if __name__ == "__main__":
    test_tactical_encoder_standalone()
    test_zero_disruption_migration_8640()
    test_end_to_end_wheel_and_throughput()
    print("ALL PHASE 2 TESTS PASSED!")
