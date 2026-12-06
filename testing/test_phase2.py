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

from training.models import hand_select as HS
from training.models.io import build_policy
from training.models.tactical import ShopPreviewEncoder, TacticalEncoder
from training.sim.env import ACTION_INDEX, ACTIONS, HS_CTX, SEL_FEATURES, obs_layout


def _groups_8640():
    """Returns canonical 22-group Phase 2 observation layout (OBS_SIZE = 8640)."""
    base_groups, _ = obs_layout()
    groups = [g for g in base_groups if g[1] < 8512]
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


def _groups_8928():
    """Returns canonical 23-group Phase 2B observation layout (OBS_SIZE = 8928)."""
    groups = list(_groups_8640())
    off = sum(r * c for _, _, r, c in groups)
    groups.append(("play_masks", off, 12, 24))
    off += 12 * 24
    assert off == 8928, f"Expected 8928, got {off}"
    return groups


def _groups_9144():
    """Returns canonical 29-group Stage A observation layout (OBS_SIZE = 9144)."""
    groups = list(_groups_8928())
    off = sum(r * c for _, _, r, c in groups)
    for name, r, c in (
        ("shop_cap_ctx", 1, 16),
        ("shop_preview", 8, 4),
        ("voucher_preview", 4, 4),
        ("pack_preview", 8, 4),
        ("joker_preview", 20, 4),
        ("cons_preview", 10, 4),
    ):
        groups.append((name, off, r, c))
        off += r * c
    assert off == 9144, f"Expected 9144, got {off}"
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
assert obs_size == 9144, f"Expected wheel OBS_SIZE=9144, got {obs_size}"
gmap = {name: (off, r, c) for name, off, r, c in groups}
assert gmap["play_preview"] == (8512, 12, 8), gmap["play_preview"]
assert gmap["tactical_ctx"] == (8608, 1, 32), gmap["tactical_ctx"]
assert gmap["play_masks"] == (8640, 12, 24), gmap["play_masks"]
assert gmap["shop_cap_ctx"] == (8928, 1, 16), gmap["shop_cap_ctx"]
assert gmap["cons_preview"] == (9104, 10, 4), gmap["cons_preview"]

from training.sim.env import ACTION_INDEX, BalatroEnv, BalatroVecEnv, DECKS
from training.models.tactical import PLAY_HAND_ACTION_NAMES

PLAY_AIDS = [ACTION_INDEX[name] for name in PLAY_HAND_ACTION_NAMES]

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
        assert buf.shape == (n_envs, 9144)
        assert np.isfinite(buf).all(), "Non-finite obs encountered in wheel test!"

        pp = buf[:, 8512:8608].reshape(n_envs, 12, 8)
        tc = buf[:, 8608:8640]
        pm = buf[:, 8640:8928].reshape(n_envs, 12, 24)
        shop_pv = buf[:, 8928:9144]
        mask = info["action_mask"]
        hmat = buf[:, gmap["hand"][0] : gmap["hand"][0] + 24 * gmap["hand"][2]].reshape(n_envs, 24, -1)
        in_combat = (mask[:, 0] > 0) | (mask[:, 1] > 0)
        in_shop_or_bs = (mask[:, 2] > 0) | (mask[:, 6] > 0) | (mask[:, 32] > 0)

        for i in range(n_envs):
            if in_combat[i]:
                combat_seen += 1
                assert (pp[i, :, 0] > 0).any(), f"Env {i} in combat had no legal play_preview rows"
                bits = int((tc[i, 8:] == 1.0).sum())
                assert 1 <= bits <= 5, f"Env {i} bad best_play_card_mask count: {bits}"
                best_ht = int(round(float(tc[i, 6]) * 12.0)) - 1
                assert np.array_equal(pm[i, best_ht], tc[i, 8:]), f"Env {i} play_masks[best_ht] != tactical_ctx[8:32]"
                for ht in range(12):
                    cnt = int((pm[i, ht] > 0.5).sum())
                    if pp[i, ht, 0] > 0.5:
                        assert 1 <= cnt <= 5, f"Env {i} ht={ht} mask count={cnt}"
                        assert mask[i, PLAY_AIDS[ht]], f"Env {i} ht={ht} action masked out"
                    else:
                        assert cnt == 0, f"Env {i} inactive ht={ht} had non-zero mask"
                assert 0.0 <= tc[i, 0] <= 1.0
                if tc[i, 0] == 1.0:
                    assert tc[i, 1] >= 1.0 - 1e-6, f"Lethal ratio < 1: {tc[i, 1]}"
                assert np.all(shop_pv[i] == 0.0), f"Combat env {i} had non-zero shop_preview obs"
            else:
                non_combat_seen += 1
                assert np.all(pp[i] == 0.0) and np.all(tc[i] == 0.0) and np.all(pm[i] == 0.0), (
                    f"Non-combat env {i} had non-zero tactical obs"
                )
                if in_shop_or_bs[i]:
                    assert shop_pv[i, 0] == 1.0, f"Shop/BlindSelect env {i} missing shop_cap_ctx[0]=1.0"

        acts = np.array([int(rng.choice(np.flatnonzero(m))) for m in mask], dtype=np.int32)
        pks = np.full((n_envs, 5), -1, dtype=np.int32)
        _, _, _, _, info = vec.step(acts, pks)
    elapsed = time.perf_counter() - t0
    us_per_step = (elapsed * 1e6) / (n_steps * n_envs)
finally:
    vec.close()

# Verify direct execution of every play_masks row cleanly executes via BalatroEnv.step
e = BalatroEnv(stake=8, reorder_mask=True, obs_hide_face_down=True)
o, inf = e.reset(seed=777)
exec_checked = 0
try:
    for _ in range(120):
        m = inf["action_mask"]
        if m[0] or m[1]:
            pm_e = o["play_masks"]
            forced = {h for h in range(24) if ((int(inf["hand_ctx"][h]) >> 9) & 1) != 0}
            for ht, aid in enumerate(PLAY_AIDS):
                if m[aid] and pm_e[ht].any():
                    picks = [h for h in range(24) if pm_e[ht, h] > 0.5 and h not in forced]
                    c_env = e.clone_env()
                    try:
                        _, _, _, _, c_inf = c_env.step((aid, picks))
                        assert not bool(c_inf["illegal"]), f"Direct play_masks[{ht}] was illegal: {aid} {picks}"
                    finally:
                        c_env.close()
                    exec_checked += 1
        act = int(rng.choice(np.flatnonzero(m)))
        o, _, term, trunc, inf = e.step((act, []))
        if term or trunc:
            o, inf = e.reset(seed=778)
finally:
    e.close()

assert exec_checked >= 1
assert combat_seen > 0 and non_combat_seen > 0, f"combat={combat_seen}, non_combat={non_combat_seen}"
print(f"WHEEL_OK obs=9144 combat={combat_seen} non_combat={non_combat_seen} exec_checked={exec_checked} us_per_env_step={us_per_step:.1f}")
"""


def test_zero_disruption_migration_8928() -> None:
    """Migrating an 8640-dim checkpoint (e.g. exit_phase4_exit_v2/best.pt) into 8928-dim Policy
    with RustMaskGate preserves step-0 logits & value bit-for-bit (< 1e-5) while activating greedy Rust mask."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups_8640 = _groups_8640()
    groups_8928 = _groups_8928()
    ckpt_v2 = Path("training/weights/exit_phase4_exit_v2/best.pt")
    ckpt = str(ckpt_v2) if ckpt_v2.exists() else "training/weights/rl_rl_run1/best.pt"

    net_old = build_policy(groups_8640, dev, weights=ckpt, critic_type="hl_gauss", aux_heads=True, len_buckets=1)
    net_new = build_policy(groups_8928, dev, weights=ckpt, critic_type="hl_gauss", aux_heads=True, len_buckets=1)
    net_old.model.eval()
    net_new.model.eval()
    assert net_new.model.rust_mask is not None

    torch.manual_seed(11)
    B = 4
    obs_new = torch.zeros(B, 8928, device=dev)
    gmap = {name: (off, r, c) for name, off, r, c in groups_8928}
    for grp, count in [("hand", 8), ("jokers", 2), ("deck", 10)]:
        off, r, c = gmap[grp]
        blk = obs_new[:, off : off + r * c].view(B, r, c)
        blk[:, :count, 0] = 1.0
        blk[:, :count, 1] = 2.0
        blk[:, :count, 2] = 10.0
        blk[:, :count, 3] = 2.0
    pm_off, pm_r, pm_c = gmap["play_masks"]
    pm_blk = obs_new[:, pm_off : pm_off + pm_r * pm_c].view(B, pm_r, pm_c)
    pm_blk[:, 10, :2] = 1.0  # Pair on cards [0, 1]
    pm_blk[:, 11, 2] = 1.0   # High Card on [2]

    sel = torch.zeros(B, len(SEL_FEATURES), device=dev)
    x_new = torch.cat([obs_new, sel], dim=1)
    x_old = torch.cat([obs_new[:, :8640], sel], dim=1)

    with torch.no_grad():
        lg_old, v_old, hand_old, glob_old, _, _ = net_old.model(x_old, extra=True)
        lg_new, v_new, hand_new, glob_new, hi_new, j_new = net_new.model(x_new, extra=True)
        max_logit_diff = float((lg_old - lg_new).abs().max().item())
        max_val_diff = float((v_old - v_new).abs().max().item())
        assert max_logit_diff < 1e-5, f"Logit drift on 8640->8928 migration: {max_logit_diff}"
        assert max_val_diff < 1e-5, f"Value drift on 8640->8928 migration: {max_val_diff}"

        # Step-0 non-lethal PLAY_PAIR preserves pointer fallback (-0.05 prior -> False),
        # while lethal PLAY_PAIR or 5-card PLAY_FLUSH activates Rust mask (+0.05 -> True, RUST_MASK_BIT)
        play_pair_id = ACTIONS.index("PLAY_PAIR")
        a_t = torch.full((B,), play_pair_id, dtype=torch.long, device=dev)
        spec_t = torch.full((B, 32, 3), -1, dtype=torch.long, device=dev)
        vi = int(net_new.model.sel_vmap[play_pair_id].item())
        spec_t[:, vi, 0] = 2
        spec_t[:, vi, 1] = 5
        spec_t[:, vi, 2] = 0b11111111
        hctx_t = torch.full((B, HS_CTX), 1 << 10, dtype=torch.int32, device=dev)
        mask_avail, gate_z, _ = net_new.model._eval_rust_mask_gate(x_new, torch.full((B,), vi, device=dev), spec_t[:, vi, 1], hand_new, glob_new)
        assert bool(mask_avail.all().item())
        assert torch.allclose(gate_z, torch.full_like(gate_z, -0.05), atol=1e-6)

        x_leth = x_new.clone()
        pp_off = gmap["play_preview"][0]
        x_leth[:, pp_off + 10 * 8 + 3] = 1.0  # mark Pair as deterministically lethal
        _, gate_z_l, _ = net_new.model._eval_rust_mask_gate(x_leth, torch.full((B,), vi, device=dev), spec_t[:, vi, 1], hand_new, glob_new)
        assert torch.allclose(gate_z_l, torch.full_like(gate_z_l, 1.5), atol=1e-6)

        pk_t, _, _, pm_t = net_new.model.decode_action_picks(
            x_leth, a_t, spec_t, hctx_t, hctx_t.cpu().numpy(), hand_new, glob_new, hi_new, j_new, greedy=True, record=True
        )
        assert (pk_t[:, :2] == torch.tensor([[0, 1]], device=dev)).all(), f"Unexpected picks: {pk_t}"
        assert ((pm_t[:, 0].long() & HS.RUST_MASK_BIT) != 0).all()

    # Verify optimizer updates flow into ALL RustMaskGate layers without collapse
    net_new.model.train()
    opt = torch.optim.Adam(net_new.model.rust_mask.parameters(), lr=1e-2)
    targets = torch.tensor([1.0, 0.0, 1.0, 1.0], device=dev)
    for _ in range(3):
        opt.zero_grad()
        out = net_new.model(x_new, extra=True)
        _, gz, _ = net_new.model._eval_rust_mask_gate(x_new, torch.full((B,), vi, device=dev), spec_t[:, vi, 1], out[2], out[3])
        loss = torch.nn.functional.binary_cross_entropy_with_logits(gz, targets)
        loss.backward()
        opt.step()
    for pname, p in net_new.model.rust_mask.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0.0, f"Zero/NaN grad on {pname}"
    print(f"PASS: test_zero_disruption_migration_8928 ({ckpt}, max_logit_diff={max_logit_diff:.2e})")


def test_end_to_end_wheel_and_throughput() -> None:
    wheels_dir = Path("training/reinforcement/antezero_sim_rs/target/wheels")
    plat = "*win_amd64*.whl" if sys.platform == "win32" else "*linux*.whl"
    wheels = sorted(wheels_dir.glob(f"antezero_sim-{plat}"), key=lambda p: p.stat().st_mtime, reverse=True)
    if not wheels:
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


def test_shop_preview_encoder_and_migration_9144() -> None:
    """Verifies ShopPreviewEncoder step-0 zero-preservation, gradient flow, and 8928->9144 migration."""
    torch.manual_seed(0)
    B, d = 4, 64
    enc = ShopPreviewEncoder(d=d, actions=ACTIONS)
    sc = torch.randn(B, 16)
    sc[:, 0] = 1.0
    shop_p = torch.randn(B, 8, 4)
    shop_p[:, :, 3] = 1.0
    vouch_p = torch.randn(B, 4, 4)
    vouch_p[:, :, 3] = 1.0
    pack_p = torch.randn(B, 8, 4)
    pack_p[:, :, 3] = 1.0
    jok_p = torch.randn(B, 20, 4)
    jok_p[:, :, 3] = 1.0
    con_p = torch.randn(B, 10, 4)
    con_p[:, :, 3] = 1.0
    base_logits = torch.randn(B, len(ACTIONS), requires_grad=True)

    gf0 = enc.global_features(sc, shop_p, vouch_p, pack_p, jok_p, con_p)
    cb0 = enc.card_token_biases(shop_p, vouch_p, pack_p, jok_p, con_p)
    lg0 = enc.apply_action_bias(base_logits, sc, shop_p, vouch_p, pack_p, jok_p, con_p)
    assert gf0.shape == (B, 2 * d) and torch.equal(gf0, torch.zeros_like(gf0))
    assert cb0.shape == (B, 78, d) and torch.equal(cb0, torch.zeros_like(cb0))
    assert lg0.shape == base_logits.shape and torch.equal(lg0, base_logits)

    loss = (
        (gf0 * torch.randn_like(gf0)).sum()
        + (cb0 * torch.randn_like(cb0)).sum()
        + (lg0 * torch.randn_like(lg0)).sum()
    )
    loss.backward()
    for name, p in enc.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0.0, (
            f"Missing/zero grad on {name}"
        )

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    groups_8928 = _groups_8928()
    groups_9144 = _groups_9144()
    ckpts = [
        p
        for p in (
            Path("training/weights/exit_phase4_exit_v2/best.pt"),
            Path("training/weights/rl_phase3_pwin_rustmask_v2/best.pt"),
        )
        if p.exists()
    ]
    if not ckpts:
        ckpts = [Path("training/weights/rl_rl_run1/best.pt")]
    for ckpt in ckpts:
        net_old = build_policy(groups_8928, dev, weights=ckpt, critic_type="hl_gauss", aux_heads=True, len_buckets=1)
        net_new = build_policy(groups_9144, dev, weights=ckpt, critic_type="hl_gauss", aux_heads=True, len_buckets=1)
        net_old.model.eval()
        net_new.model.eval()
        assert net_new.model.shop_preview is not None

        obs_9144 = torch.zeros(B, 9144, device=dev)
        gmap = {name: (off, r, c) for name, off, r, c in groups_9144}
        for grp, count in [("hand", 8), ("jokers", 2), ("shop", 2), ("consumables", 1), ("deck", 10)]:
            off, r, c = gmap[grp]
            blk = obs_9144[:, off : off + r * c].view(B, r, c)
            blk[:, :count, 0] = 1.0
            blk[:, :count, 1] = 2.0
            blk[:, :count, 2] = 10.0
            blk[:, :count, 3] = 2.0
        obs_9144[:, 8928:9144] = torch.randn(B, 9144 - 8928, device=dev) * 0.5
        obs_9144[:, 8928] = 1.0
        for grp in ("shop_preview", "voucher_preview", "pack_preview", "joker_preview", "cons_preview"):
            off, r, c = gmap[grp]
            obs_9144[:, off : off + r * c].view(B, r, c)[:, :, 3] = 1.0
        sel = torch.zeros(B, len(SEL_FEATURES), device=dev)
        x_new = torch.cat([obs_9144, sel], dim=1)
        x_old = torch.cat([obs_9144[:, :8928], sel], dim=1)
        with torch.no_grad():
            lg_old, v_old = net_old.model(x_old, extra=False)
            lg_new, v_new = net_new.model(x_new, extra=False)
        max_ld = float((lg_old - lg_new).abs().max().item())
        max_vd = float((v_old - v_new).abs().max().item())
        assert max_ld < 1e-5, f"Logit drift on 8928->9144 migration ({ckpt}): {max_ld}"
        assert max_vd < 1e-5, f"Value drift on 8928->9144 migration ({ckpt}): {max_vd}"

        net_new.model.train()
        lg_t, v_t = net_new.model(x_new, extra=False)
        (lg_t[:, ACTION_INDEX["BUY_0"]].sum() + lg_t[:, ACTION_INDEX["SKIP_BLIND"]].sum() + v_t.sum()).backward()
        for pname, p in net_new.model.shop_preview.named_parameters():
            assert p.grad is not None and torch.isfinite(p.grad).all(), f"Bad grad on {pname}"
    print(f"PASS: test_shop_preview_encoder_and_migration_9144 (ckpts={[c.parent.name for c in ckpts]})")


if __name__ == "__main__":
    test_tactical_encoder_standalone()
    test_zero_disruption_migration_8640()
    test_zero_disruption_migration_8928()
    test_shop_preview_encoder_and_migration_9144()
    test_end_to_end_wheel_and_throughput()
    print("ALL PHASE 2 TESTS PASSED!")
