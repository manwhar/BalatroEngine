"""Rollout buffer and Generalized Advantage Estimation (GAE)."""

from __future__ import annotations

from typing import NamedTuple

import torch


class Batch(NamedTuple):
    """Flattened `(T * E)` rollout step tensors + GAE advantages, returns, and optional aux targets."""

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
    ret_win: torch.Tensor | None = None
    ret_ante: torch.Tensor | None = None
    ret_dlr: torch.Tensor | None = None
    dlr_mask: torch.Tensor | None = None
    behav_logp: torch.Tensor | None = None
    ret_surv: torch.Tensor | None = None
    group_id: torch.Tensor | None = None
    ep_len: torch.Tensor | None = None
    actor_mask: torch.Tensor | None = None
    seed_folds: torch.Tensor | None = None


def explained_variance(y_pred: torch.Tensor, y_true: torch.Tensor) -> float:
    """Computes `1 - Var(y_true - y_pred) / Var(y_true)` safely."""
    var_y = float(y_true.var(unbiased=False).item())
    if var_y < 1e-8:
        return 0.0
    var_diff = float((y_true - y_pred).var(unbiased=False).item())
    return float(max(-10.0, 1.0 - var_diff / var_y))


class RolloutBuffer:
    """Pre-allocated `T x E` rollout storage with optional CPU pinned `x` buffer and aux targets."""

    def __init__(
        self,
        T: int,
        E: int,
        obs_dim: int,
        n_actions: int,
        dev: torch.device,
        buf_dev: torch.device,
        *,
        track_aux: bool = False,
    ) -> None:
        self.T = int(T)
        self.E = int(E)
        self.dev = dev
        self.buf_dev = buf_dev
        self.track_aux = bool(track_aux)

        pin = buf_dev.type == "cpu" and dev.type == "cuda"
        try:
            self.x = torch.zeros((self.T, self.E, obs_dim), dtype=torch.float32, device=buf_dev, pin_memory=pin)
        except RuntimeError:
            self.x = torch.zeros((self.T, self.E, obs_dim), dtype=torch.float32, device=buf_dev, pin_memory=False)
        self.m = torch.zeros((self.T, self.E, n_actions), dtype=torch.bool, device=dev)
        self.a = torch.zeros((self.T, self.E), dtype=torch.long, device=dev)
        self.lp = torch.zeros((self.T, self.E), dtype=torch.float32, device=dev)
        self.behav_lp = torch.zeros((self.T, self.E), dtype=torch.float32, device=dev)
        self.v = torch.zeros((self.T, self.E), dtype=torch.float32, device=dev)
        self.r = torch.zeros((self.T, self.E), dtype=torch.float32, device=dev)
        self.d = torch.zeros((self.T, self.E), dtype=torch.float32, device=dev)
        self.pk = torch.full((self.T, self.E, 5), -1, dtype=torch.long, device=dev)
        self.sp = torch.zeros((self.T, self.E, 4), dtype=torch.long, device=dev)
        self.pm = torch.zeros((self.T, self.E, 5), dtype=torch.int32, device=dev)
        self.is_pool = torch.zeros((self.T, self.E), dtype=torch.bool, device=dev)
        self.ante = torch.zeros((self.T, self.E), dtype=torch.int32, device=dev)
        self.actor_mask = torch.ones((self.T, self.E), dtype=torch.bool, device=dev)

        if self.track_aux:
            self.r_win = torch.zeros((self.T, self.E), dtype=torch.float32, device=dev)
            self.d_win = torch.zeros((self.T, self.E), dtype=torch.float32, device=dev)
            self.r_ante = torch.zeros((self.T, self.E), dtype=torch.float32, device=dev)
            self.d_ante = torch.zeros((self.T, self.E), dtype=torch.float32, device=dev)
            self.dlr_sym = torch.zeros((self.T, self.E), dtype=torch.float32, device=dev)

        # Pinned CPU staging buffers so collect() does zero tiny per-step H2D outcome/aux copies.
        use_pin = dev.type == "cuda"
        self._stage_r = torch.zeros((self.T, self.E), dtype=torch.float32, pin_memory=use_pin)
        self._stage_d = torch.zeros((self.T, self.E), dtype=torch.float32, pin_memory=use_pin)
        self._stage_is_pool = torch.zeros((self.T, self.E), dtype=torch.bool, pin_memory=use_pin)
        self._stage_ante = torch.zeros((self.T, self.E), dtype=torch.int32, pin_memory=use_pin)
        self._stage_r_np = self._stage_r.numpy()
        self._stage_d_np = self._stage_d.numpy()
        self._stage_is_pool_np = self._stage_is_pool.numpy()
        self._stage_ante_np = self._stage_ante.numpy()
        if self.track_aux:
            self._stage_r_win = torch.zeros((self.T, self.E), dtype=torch.float32, pin_memory=use_pin)
            self._stage_d_win = torch.zeros((self.T, self.E), dtype=torch.float32, pin_memory=use_pin)
            self._stage_r_ante = torch.zeros((self.T, self.E), dtype=torch.float32, pin_memory=use_pin)
            self._stage_d_ante = torch.zeros((self.T, self.E), dtype=torch.float32, pin_memory=use_pin)
            self._stage_dlr = torch.zeros((self.T, self.E), dtype=torch.float32, pin_memory=use_pin)
            self._stage_r_win_np = self._stage_r_win.numpy()
            self._stage_d_win_np = self._stage_d_win.numpy()
            self._stage_r_ante_np = self._stage_r_ante.numpy()
            self._stage_d_ante_np = self._stage_d_ante.numpy()
            self._stage_dlr_np = self._stage_dlr.numpy()
        self._outcomes_dirty = False
        self._aux_dirty = False
        self._meta_dirty = False

    def store_step(
        self,
        t: int,
        x,
        mask,
        a,
        lp,
        v,
        pk,
        sp,
        pm,
        is_pool,
        ante,
        behav_lp: torch.Tensor | None = None,
        actor_mask: torch.Tensor | None = None,
    ) -> None:
        self.x[t].copy_(x if self.buf_dev == x.device else x.to(self.buf_dev, non_blocking=True))
        self.m[t] = mask
        self.a[t] = a
        self.lp[t] = lp
        self.behav_lp[t] = lp if behav_lp is None else behav_lp
        self.v[t] = v
        self.pk[t] = pk
        self.sp[t] = sp
        self.pm[t] = pm
        if isinstance(is_pool, torch.Tensor):
            self.is_pool[t] = is_pool
        else:
            self._stage_is_pool_np[t] = is_pool
            self._meta_dirty = True
        if isinstance(ante, torch.Tensor):
            self.ante[t] = ante
        else:
            self._stage_ante_np[t] = ante
            self._meta_dirty = True
        if actor_mask is None:
            self.actor_mask[t].fill_(True)
        else:
            self.actor_mask[t] = actor_mask.bool()

    def stage_step_meta_slice(self, t: int, sl: slice, is_pool, ante) -> None:
        """Pure-CPU slice write for double-buffered collectors (flushed once per rollout)."""
        self._stage_is_pool_np[t, sl] = is_pool
        self._stage_ante_np[t, sl] = ante
        self._meta_dirty = True

    def stage_outcome_slice(self, t: int, sl: slice, r, done) -> None:
        self._stage_r_np[t, sl] = r
        self._stage_d_np[t, sl] = done
        self._outcomes_dirty = True

    def stage_aux_slice(self, t: int, sl: slice, won_step, done_win, ante_up, done_ante, dollars_sym) -> None:
        if not self.track_aux:
            return
        self._stage_r_win_np[t, sl] = won_step
        self._stage_d_win_np[t, sl] = done_win
        self._stage_r_ante_np[t, sl] = ante_up
        self._stage_d_ante_np[t, sl] = done_ante
        self._stage_dlr_np[t, sl] = dollars_sym
        self._aux_dirty = True

    def store_outcome(self, t: int, r, done) -> None:
        self._stage_r_np[t] = r
        self._stage_d_np[t] = done
        self._outcomes_dirty = True

    def store_aux(self, t: int, won_step, done_win, ante_up, done_ante, dollars_sym) -> None:
        """Stages per-step auxiliary outcome signals in pinned RAM (flushed once in `flush_outcomes_to_gpu`)."""
        if not self.track_aux:
            return
        self._stage_r_win_np[t] = won_step
        self._stage_d_win_np[t] = done_win
        self._stage_r_ante_np[t] = ante_up
        self._stage_d_ante_np[t] = done_ante
        self._stage_dlr_np[t] = dollars_sym
        self._aux_dirty = True

    def flush_outcomes_to_gpu(self) -> None:
        """Flushes all staged pinned-CPU outcomes/aux/meta to GPU in single contiguous async copies."""
        if self._meta_dirty:
            self.is_pool.copy_(self._stage_is_pool, non_blocking=True)
            self.ante.copy_(self._stage_ante, non_blocking=True)
            self._meta_dirty = False
        if self._outcomes_dirty:
            self.r.copy_(self._stage_r, non_blocking=True)
            self.d.copy_(self._stage_d, non_blocking=True)
            self._outcomes_dirty = False
        if self.track_aux and self._aux_dirty:
            self.r_win.copy_(self._stage_r_win, non_blocking=True)
            self.d_win.copy_(self._stage_d_win, non_blocking=True)
            self.r_ante.copy_(self._stage_r_ante, non_blocking=True)
            self.d_ante.copy_(self._stage_d_ante, non_blocking=True)
            self.dlr_sym.copy_(self._stage_dlr, non_blocking=True)
            self._aux_dirty = False

    def gae(
        self,
        last_v: torch.Tensor,
        gamma: float,
        lam: float,
        last_aux: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> Batch:
        """Computes GAE advantages & returns (plus unbiased bootstrapped aux targets if tracked)."""
        self.flush_outcomes_to_gpu()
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

        ret_win = ret_ante = ret_dlr = dlr_mask = None
        if self.track_aux:
            boot_win = last_aux[0].float() if last_aux is not None else torch.zeros(E, device=self.dev)
            boot_ante = last_aux[1].float() if last_aux is not None else torch.zeros(E, device=self.dev)
            rw = torch.zeros_like(self.r_win)
            ra = torch.zeros_like(self.r_ante)
            cur_w = boot_win
            cur_a = boot_ante
            for t in reversed(range(T)):
                cur_w = self.r_win[t] + (1.0 - self.d_win[t]) * cur_w
                cur_a = self.r_ante[t] + (1.0 - self.d_ante[t]) * cur_a
                rw[t] = cur_w.clamp(0.0, 1.0)
                ra[t] = cur_a.clamp(0.0, 1.0)

            # Vectorized 8-step-ahead (or terminal) symlog(dollars) economy forecast
            horizon = min(8, max(1, T - 1))
            rd = self.dlr_sym.clone()
            dm = torch.zeros_like(self.dlr_sym)
            if T > 1:
                dm[: T - 1] = 1.0
                alive = torch.ones((T, E), dtype=torch.bool, device=self.dev)
                for k in range(1, horizon + 1):
                    end_t = T - k
                    if end_t <= 0:
                        break
                    alive_step = alive[:end_t] & (self.d[k - 1 : k - 1 + end_t] <= 0.5)
                    rd[:end_t] = torch.where(alive_step, self.dlr_sym[k : k + end_t], rd[:end_t])
                    alive[:end_t] = alive_step
                rd = rd * dm
            else:
                rd.zero_()
            ret_win = rw.reshape(-1)
            ret_ante = ra.reshape(-1)
            ret_dlr = rd.reshape(-1)
            dlr_mask = dm.reshape(-1)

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
            ret_win=ret_win,
            ret_ante=ret_ante,
            ret_dlr=ret_dlr,
            dlr_mask=dlr_mask,
            behav_logp=self.behav_lp.reshape(-1),
            actor_mask=None if bool(self.actor_mask.all().item()) else self.actor_mask.reshape(-1),
        )
