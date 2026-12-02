"""Rollout buffer and Generalized Advantage Estimation (GAE)."""

from __future__ import annotations

from typing import NamedTuple

import torch


class Batch(NamedTuple):
    """Flattened `(T * E)` rollout step tensors + GAE advantages and returns."""

    x: torch.Tensor
    mask: torch.Tensor
    actions: torch.Tensor
    logp: torch.Tensor
    adv: torch.Tensor
    ret: torch.Tensor
    picks: torch.Tensor
    specs: torch.Tensor
    pick_masks: torch.Tensor
    values: torch.Tensor
    is_pool: torch.Tensor
    ante: torch.Tensor


def explained_variance(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    """Computes `1 - Var(y_true - y_pred) / Var(y_true)` safely."""
    var_y = float(y_true.var(unbiased=False).item())
    if var_y < 1e-8:
        return 0.0
    var_diff = float((y_true - y_pred).var(unbiased=False).item())
    return float(max(-10.0, 1.0 - var_diff / var_y))


class RolloutBuffer:
    """Pre-allocated `T x E` rollout storage with optional CPU pinned `x` buffer."""

    def __init__(self, T: int, E: int, obs_dim: int, n_actions: int, dev: torch.device, buf_dev: torch.device) -> None:
        self.T = int(T)
        self.E = int(E)
        self.dev = dev
        self.buf_dev = buf_dev

        pin = buf_dev.type == "cpu" and dev.type == "cuda"
        self.x = torch.zeros((self.T, self.E, obs_dim), dtype=torch.float32, device=buf_dev, pin_memory=pin)
        self.m = torch.zeros((self.T, self.E, n_actions), dtype=torch.bool, device=dev)
        self.a = torch.zeros((self.T, self.E), dtype=torch.long, device=dev)
        self.lp = torch.zeros((self.T, self.E), dtype=torch.float32, device=dev)
        self.v = torch.zeros((self.T, self.E), dtype=torch.float32, device=dev)
        self.r = torch.zeros((self.T, self.E), dtype=torch.float32, device=dev)
        self.d = torch.zeros((self.T, self.E), dtype=torch.float32, device=dev)
        self.pk = torch.full((self.T, self.E, 5), -1, dtype=torch.long, device=dev)
        self.sp = torch.zeros((self.T, self.E, 4), dtype=torch.long, device=dev)
        self.pm = torch.zeros((self.T, self.E, 5), dtype=torch.int32, device=dev)
        self.is_pool = torch.zeros((self.T, self.E), dtype=torch.bool, device=dev)
        self.ante = torch.zeros((self.T, self.E), dtype=torch.int32, device=dev)

    def store_step(self, t: int, x, mask, a, lp, v, pk, sp, pm, is_pool, ante) -> None:
        self.x[t].copy_(x if self.buf_dev == x.device else x.to(self.buf_dev, non_blocking=True))
        self.m[t] = mask
        self.a[t] = a
        self.lp[t] = lp
        self.v[t] = v
        self.pk[t] = pk
        self.sp[t] = sp
        self.pm[t] = pm
        self.is_pool[t] = is_pool
        self.ante[t] = ante

    def store_outcome(self, t: int, r, done) -> None:
        self.r[t] = torch.from_numpy(r).to(self.dev, non_blocking=True)
        self.d[t] = torch.from_numpy(done.astype("float32")).to(self.dev, non_blocking=True)

    def gae(self, last_v: torch.Tensor, gamma: float, lam: float) -> Batch:
        """Computes GAE advantages & returns and returns flattened `Batch`."""
        T, E = self.T, self.E
        adv = torch.zeros_like(self.r)
        g = torch.zeros(E, device=self.dev)
        for t in reversed(range(T)):
            nv = last_v if t == T - 1 else self.v[t + 1]
            nd = 1.0 - self.d[t]
            delta = self.r[t] + gamma * nv * nd - self.v[t]
            g = delta + gamma * lam * nd * g
            adv[t] = g
        ret = adv + self.v
        flat = lambda b: b.reshape(T * E, *b.shape[2:])
        return Batch(
            x=flat(self.x),
            mask=flat(self.m),
            actions=flat(self.a),
            logp=flat(self.lp),
            adv=adv.reshape(-1),
            ret=ret.reshape(-1),
            picks=flat(self.pk),
            specs=flat(self.sp),
            pick_masks=flat(self.pm),
            values=self.v.reshape(-1),
            is_pool=self.is_pool.reshape(-1),
            ante=self.ante.reshape(-1),
        )
