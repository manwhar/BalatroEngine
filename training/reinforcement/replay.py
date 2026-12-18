"""Prioritized search-trace replay dataset for Expert Iteration (`ex_it.py`).

Uses `torch.float32` observations so exact discrete card/joker/voucher/tag IDs
(`>= 256`, e.g. `center_id`) are never rounded by `bfloat16`'s 7-bit mantissa,
while storing Completed-Q root candidate tables (`<= 8` arms) for Gumbel
policy distillation & StED hinge losses.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import numpy as np
import torch


class SearchReplayDataset:
    """Fixed-capacity CPU ring buffer with prioritized sampling and importance weights."""

    def __init__(
        self,
        capacity: int,
        obs_dim: int,
        n_actions: int,
        *,
        alpha: float = 0.6,
        beta: float = 0.4,
    ) -> None:
        self.capacity = max(1, int(capacity))
        self.obs_dim = int(obs_dim)
        self.n_actions = int(n_actions)
        self.alpha = float(alpha)
        self.beta = float(beta)

        self.obs = torch.zeros((self.capacity, self.obs_dim), dtype=torch.float32)
        self.mask = torch.zeros((self.capacity, self.n_actions), dtype=torch.bool)
        self.pi_search = torch.zeros((self.capacity, self.n_actions), dtype=torch.float32)
        self.action = torch.zeros(self.capacity, dtype=torch.int32)
        self.sel_spec = torch.zeros((self.capacity, 4), dtype=torch.int32)
        self.picks = torch.full((self.capacity, 5), -1, dtype=torch.int8)
        self.pick_masks = torch.zeros((self.capacity, 5), dtype=torch.int32)
        self.z_win = torch.zeros(self.capacity, dtype=torch.float32)
        self.z_ante = torch.zeros(self.capacity, dtype=torch.float32)
        self.z_dlr = torch.zeros(self.capacity, dtype=torch.float32)
        self.dlr_mask = torch.zeros(self.capacity, dtype=torch.float32)
        self.z_surv = torch.zeros((self.capacity, 7), dtype=torch.float32)
        self.has_z_surv = torch.zeros(self.capacity, dtype=torch.bool)
        self.q_search = torch.zeros(self.capacity, dtype=torch.float32)
        self.v_prior = torch.zeros(self.capacity, dtype=torch.float32)
        self.overrode = torch.zeros(self.capacity, dtype=torch.bool)
        self.actor_mask = torch.ones(self.capacity, dtype=torch.bool)
        self.is_full_search = torch.ones(self.capacity, dtype=torch.bool)
        self.cand_actions = torch.full((self.capacity, 8), -1, dtype=torch.int32)
        self.cand_qs = torch.zeros((self.capacity, 8), dtype=torch.float32)
        self.cand_priors = torch.zeros((self.capacity, 8), dtype=torch.float32)
        self.cand_valid = torch.zeros((self.capacity, 8), dtype=torch.bool)
        self.ep_seed = torch.full((self.capacity,), -1, dtype=torch.int64)

        self.priorities = np.zeros(self.capacity, dtype=np.float64)
        self.ptr = 0
        self.size = 0
        self.total_added = 0

    def __len__(self) -> int:
        return self.size

    @staticmethod
    def compute_priorities(
        q_search: np.ndarray,
        v_prior: np.ndarray,
        kl_search_prior: np.ndarray,
        overrode: np.ndarray,
    ) -> np.ndarray:
        """Prioritizes turning points: high search-vs-prior surprise, policy shift, and overrides."""
        surprise = np.abs(np.asarray(q_search, dtype=np.float64) - np.asarray(v_prior, dtype=np.float64))
        kl = np.clip(np.asarray(kl_search_prior, dtype=np.float64), 0.0, 10.0)
        ov = np.where(np.asarray(overrode, dtype=bool), 0.75, 0.0)
        return np.maximum(0.05, surprise + 0.25 * kl + ov + 0.1)

    def add_batch(
        self,
        *,
        obs: torch.Tensor | np.ndarray,
        mask: torch.Tensor | np.ndarray,
        pi_search: torch.Tensor | np.ndarray,
        action: torch.Tensor | np.ndarray,
        sel_spec: torch.Tensor | np.ndarray,
        picks: torch.Tensor | np.ndarray,
        pick_masks: torch.Tensor | np.ndarray,
        z_win: torch.Tensor | np.ndarray,
        z_ante: torch.Tensor | np.ndarray,
        z_dlr: torch.Tensor | np.ndarray,
        dlr_mask: torch.Tensor | np.ndarray,
        q_search: torch.Tensor | np.ndarray,
        v_prior: torch.Tensor | np.ndarray,
        overrode: torch.Tensor | np.ndarray,
        priorities: np.ndarray | None = None,
        actor_mask: torch.Tensor | np.ndarray | None = None,
        ep_seed: torch.Tensor | np.ndarray | None = None,
        is_full_search: torch.Tensor | np.ndarray | None = None,
        cand_actions: torch.Tensor | np.ndarray | None = None,
        cand_qs: torch.Tensor | np.ndarray | None = None,
        cand_priors: torch.Tensor | np.ndarray | None = None,
        cand_valid: torch.Tensor | np.ndarray | None = None,
        z_surv: torch.Tensor | np.ndarray | None = None,
    ) -> int:
        """Inserts a batch of completed search-guided transitions into the ring buffer."""
        obs_t = torch.as_tensor(obs, dtype=torch.float32).cpu()
        n = int(obs_t.shape[0])
        if n == 0:
            return 0
        if int(obs_t.shape[1]) != self.obs_dim:
            raise ValueError(f"obs_dim mismatch: got {obs_t.shape[1]}, expected {self.obs_dim}")
        if priorities is None:
            kl_dummy = np.zeros(n, dtype=np.float64)
            prio = self.compute_priorities(
                np.asarray(q_search, dtype=np.float64),
                np.asarray(v_prior, dtype=np.float64),
                kl_dummy,
                np.asarray(overrode, dtype=bool),
            )
        else:
            prio = np.maximum(1e-3, np.asarray(priorities, dtype=np.float64))

        cap = self.capacity
        raw_idx = (np.arange(n, dtype=np.int64) + self.ptr) % cap
        idx = raw_idx
        next_ptr = int((self.ptr + n) % cap)
        if n < cap and bool(self.overrode[torch.from_numpy(raw_idx)].any()):
            cur_ov = int(self.overrode[: self.size].sum().item())
            if cur_ov < max(1, cap // 4):
                order = (np.arange(cap, dtype=np.int64) + self.ptr) % cap
                prot = self.overrode[torch.from_numpy(order)].numpy()
                avail = order[~prot]
                if len(avail) >= n:
                    idx = avail[:n]
                    next_ptr = int((idx[-1] + 1) % cap)
        idx_t = torch.from_numpy(idx)

        self.obs[idx_t] = obs_t
        self.mask[idx_t] = torch.as_tensor(mask, dtype=torch.bool).cpu()
        self.pi_search[idx_t] = torch.as_tensor(pi_search, dtype=torch.float32).cpu()
        self.action[idx_t] = torch.as_tensor(action, dtype=torch.int32).cpu()
        self.sel_spec[idx_t] = torch.as_tensor(sel_spec, dtype=torch.int32).cpu()
        self.picks[idx_t] = torch.as_tensor(picks, dtype=torch.int8).cpu()
        self.pick_masks[idx_t] = torch.as_tensor(pick_masks, dtype=torch.int32).cpu()
        self.z_win[idx_t] = torch.as_tensor(z_win, dtype=torch.float32).cpu()
        self.z_ante[idx_t] = torch.as_tensor(z_ante, dtype=torch.float32).cpu()
        self.z_dlr[idx_t] = torch.as_tensor(z_dlr, dtype=torch.float32).cpu()
        self.dlr_mask[idx_t] = torch.as_tensor(dlr_mask, dtype=torch.float32).cpu()
        if z_surv is not None:
            self.z_surv[idx_t] = torch.as_tensor(z_surv, dtype=torch.float32).cpu()
            self.has_z_surv[idx_t] = True
        else:
            self.z_surv[idx_t] = 0.0
            self.has_z_surv[idx_t] = False
        self.q_search[idx_t] = torch.as_tensor(q_search, dtype=torch.float32).cpu()
        self.v_prior[idx_t] = torch.as_tensor(v_prior, dtype=torch.float32).cpu()
        self.overrode[idx_t] = torch.as_tensor(overrode, dtype=torch.bool).cpu()
        self.actor_mask[idx_t] = (
            torch.ones(n, dtype=torch.bool)
            if actor_mask is None
            else torch.as_tensor(actor_mask, dtype=torch.bool).cpu()
        )
        self.ep_seed[idx_t] = (
            torch.full((n,), -1, dtype=torch.int64)
            if ep_seed is None
            else torch.as_tensor(ep_seed, dtype=torch.int64).cpu()
        )
        self.is_full_search[idx_t] = (
            torch.ones(n, dtype=torch.bool)
            if is_full_search is None
            else torch.as_tensor(is_full_search, dtype=torch.bool).cpu()
        )
        if cand_actions is not None and cand_qs is not None and cand_priors is not None and cand_valid is not None:
            self.cand_actions[idx_t] = torch.as_tensor(cand_actions, dtype=torch.int32).cpu()
            self.cand_qs[idx_t] = torch.as_tensor(cand_qs, dtype=torch.float32).cpu()
            self.cand_priors[idx_t] = torch.as_tensor(cand_priors, dtype=torch.float32).cpu()
            self.cand_valid[idx_t] = torch.as_tensor(cand_valid, dtype=torch.bool).cpu()
        else:
            self.cand_actions[idx_t] = -1
            self.cand_qs[idx_t] = 0.0
            self.cand_priors[idx_t] = 0.0
            self.cand_valid[idx_t] = False
        self.priorities[idx] = prio

        self.ptr = next_ptr
        self.size = min(self.capacity, self.size + n)
        self.total_added += n
        return n

    def sample(
        self,
        batch_size: int,
        rng: np.random.Generator,
        device: torch.device,
        *,
        override_frac: float = 0.0,
        full_search_frac: float = 0.0,
    ) -> dict[str, torch.Tensor]:
        """Samples a prioritized minibatch with optional override/full-search stratification and IS weights."""
        if self.size == 0:
            raise RuntimeError("Cannot sample from empty SearchReplayDataset")
        n = min(self.size, int(batch_size)) if self.size < batch_size else int(batch_size)
        ov_frac = float(np.clip(override_frac, 0.0, 1.0))
        fs_frac = float(np.clip(full_search_frac, 0.0, max(0.0, 1.0 - ov_frac)))
        parts_idx: list[np.ndarray] = []
        parts_w: list[np.ndarray] = []
        taken = 0
        if ov_frac > 0.0:
            ov_pool = np.flatnonzero(self.overrode[: self.size].numpy())
            if ov_pool.size > 0:
                n_ov = min(n - taken, max(1, int(round(n * ov_frac))))
                parts_idx.append(rng.choice(ov_pool, size=n_ov, replace=(ov_pool.size < n_ov)).astype(np.int64))
                parts_w.append(np.ones(n_ov, dtype=np.float32))
                taken += n_ov
        if fs_frac > 0.0 and taken < n:
            fs_mask = (self.is_full_search[: self.size] & self.actor_mask[: self.size]).numpy()
            fs_pool = np.flatnonzero(fs_mask)
            if fs_pool.size > 0:
                n_fs = min(n - taken, max(1, int(round(n * fs_frac))))
                parts_idx.append(rng.choice(fs_pool, size=n_fs, replace=(fs_pool.size < n_fs)).astype(np.int64))
                parts_w.append(np.ones(n_fs, dtype=np.float32))
                taken += n_fs

        n_gen = n - taken
        if n_gen > 0:
            if self.alpha <= 0.0:
                gen_idx = rng.integers(0, self.size, size=n_gen, dtype=np.int64)
                is_w_gen = np.ones(n_gen, dtype=np.float32)
            else:
                p = np.power(self.priorities[: self.size], self.alpha)
                p_sum = float(p.sum())
                probs = (p / p_sum) if p_sum > 0.0 else np.full(self.size, 1.0 / self.size)
                rep = (self.size < batch_size) if taken == 0 else (self.size < n_gen)
                gen_idx = rng.choice(self.size, size=n_gen, replace=rep, p=probs).astype(np.int64)
                if self.beta > 0.0:
                    is_w_gen = np.power(np.maximum(1e-12, self.size * probs[gen_idx]), -self.beta)
                    is_w_gen = (is_w_gen / max(1e-8, float(is_w_gen.max()))).astype(np.float32)
                else:
                    is_w_gen = np.ones(n_gen, dtype=np.float32)
            parts_idx.append(gen_idx)
            parts_w.append(is_w_gen)

        if len(parts_idx) == 1:
            idx, is_w = parts_idx[0], parts_w[0]
        else:
            idx = np.concatenate(parts_idx)
            is_w = np.concatenate(parts_w)
            perm = rng.permutation(n)
            idx = idx[perm]
            is_w = is_w[perm]

        idx_t = torch.from_numpy(idx)
        return {
            "obs": self.obs[idx_t].to(device=device, dtype=torch.float32, non_blocking=True),
            "mask": self.mask[idx_t].to(device=device, non_blocking=True),
            "pi_search": self.pi_search[idx_t].to(device=device, non_blocking=True),
            "action": self.action[idx_t].to(device=device, dtype=torch.long, non_blocking=True),
            "sel_spec": self.sel_spec[idx_t].to(device=device, dtype=torch.long, non_blocking=True),
            "picks": self.picks[idx_t].to(device=device, dtype=torch.long, non_blocking=True),
            "pick_masks": self.pick_masks[idx_t].to(device=device, dtype=torch.int32, non_blocking=True),
            "z_win": self.z_win[idx_t].to(device=device, non_blocking=True),
            "z_ante": self.z_ante[idx_t].to(device=device, non_blocking=True),
            "z_dlr": self.z_dlr[idx_t].to(device=device, non_blocking=True),
            "dlr_mask": self.dlr_mask[idx_t].to(device=device, non_blocking=True),
            "z_surv": self.z_surv[idx_t].to(device=device, non_blocking=True),
            "has_z_surv": self.has_z_surv[idx_t].to(device=device, non_blocking=True),
            "overrode": self.overrode[idx_t].to(device=device, non_blocking=True),
            "actor_mask": self.actor_mask[idx_t].to(device=device, non_blocking=True),
            "is_full_search": self.is_full_search[idx_t].to(device=device, non_blocking=True),
            "cand_actions": self.cand_actions[idx_t].to(device=device, dtype=torch.long, non_blocking=True),
            "cand_qs": self.cand_qs[idx_t].to(device=device, non_blocking=True),
            "cand_priors": self.cand_priors[idx_t].to(device=device, non_blocking=True),
            "cand_valid": self.cand_valid[idx_t].to(device=device, non_blocking=True),
            "ep_seed": self.ep_seed[idx_t].to(device=device, dtype=torch.long, non_blocking=True),
            "weights": torch.from_numpy(is_w).to(device=device, non_blocking=True),
        }

    def save(self, path: str | Path) -> Path:
        """Atomically writes active buffer contents to disk for resumable ExIt runs."""
        dst = Path(path)
        dst.parent.mkdir(parents=True, exist_ok=True)
        n = self.size
        payload: dict[str, Any] = {
            "obs": self.obs[:n].clone(),
            "mask": self.mask[:n].clone(),
            "pi_search": self.pi_search[:n].clone(),
            "action": self.action[:n].clone(),
            "sel_spec": self.sel_spec[:n].clone(),
            "picks": self.picks[:n].clone(),
            "pick_masks": self.pick_masks[:n].clone(),
            "z_win": self.z_win[:n].clone(),
            "z_ante": self.z_ante[:n].clone(),
            "z_dlr": self.z_dlr[:n].clone(),
            "dlr_mask": self.dlr_mask[:n].clone(),
            "z_surv": self.z_surv[:n].clone(),
            "has_z_surv": self.has_z_surv[:n].clone(),
            "q_search": self.q_search[:n].clone(),
            "v_prior": self.v_prior[:n].clone(),
            "overrode": self.overrode[:n].clone(),
            "actor_mask": self.actor_mask[:n].clone(),
            "is_full_search": self.is_full_search[:n].clone(),
            "cand_actions": self.cand_actions[:n].clone(),
            "cand_qs": self.cand_qs[:n].clone(),
            "cand_priors": self.cand_priors[:n].clone(),
            "cand_valid": self.cand_valid[:n].clone(),
            "ep_seed": self.ep_seed[:n].clone(),
            "priorities": self.priorities[:n].copy(),
            "obs_dim": self.obs_dim,
            "size": n,
            "ptr": self.ptr,
            "total_added": self.total_added,
        }
        tmp = dst.with_name(dst.name + ".tmp")
        torch.save(payload, tmp)
        os.replace(tmp, dst)
        return dst

    def load(self, path: str | Path) -> int:
        """Loads saved replay transitions up to `self.capacity` and returns loaded count."""
        p = Path(path)
        if not p.exists():
            return 0
        try:
            data = torch.load(p, map_location="cpu", weights_only=False, mmap=True)
        except RuntimeError:
            data = torch.load(p, map_location="cpu", weights_only=False)
        n_saved = int(data["size"])
        saved_obs_dim = int(data.get("obs_dim", data["obs"].shape[1]))
        if saved_obs_dim != self.obs_dim:
            raise ValueError(f"Replay obs_dim mismatch ({saved_obs_dim} vs current {self.obs_dim}) at {p}")
        n = min(self.capacity, n_saved)
        if n <= 0:
            return 0
        src = slice(n_saved - n, n_saved)
        self.obs[:n] = data["obs"][src].to(dtype=torch.float32)
        self.mask[:n] = data["mask"][src]
        self.pi_search[:n] = data["pi_search"][src]
        self.action[:n] = data["action"][src]
        self.sel_spec[:n] = data["sel_spec"][src]
        self.picks[:n] = data["picks"][src]
        self.pick_masks[:n] = data["pick_masks"][src]
        self.z_win[:n] = data["z_win"][src]
        self.z_ante[:n] = data["z_ante"][src]
        self.z_dlr[:n] = data["z_dlr"][src]
        self.dlr_mask[:n] = data["dlr_mask"][src]
        if "z_surv" in data and "has_z_surv" in data:
            self.z_surv[:n] = data["z_surv"][src].to(dtype=torch.float32)
            self.has_z_surv[:n] = data["has_z_surv"][src].to(dtype=torch.bool)
        else:
            self.z_surv[:n].zero_()
            self.has_z_surv[:n].zero_()
        self.q_search[:n] = data["q_search"][src]
        self.v_prior[:n] = data["v_prior"][src]
        self.overrode[:n] = data["overrode"][src]
        if "actor_mask" in data:
            self.actor_mask[:n] = data["actor_mask"][src]
        else:
            self.actor_mask[:n].fill_(True)
        if "ep_seed" in data:
            self.ep_seed[:n] = data["ep_seed"][src].to(dtype=torch.int64)
        else:
            self.ep_seed[:n].fill_(-1)
        if "is_full_search" in data:
            self.is_full_search[:n] = data["is_full_search"][src].to(dtype=torch.bool)
        else:
            self.is_full_search[:n].fill_(True)
        if "cand_actions" in data and "cand_qs" in data and "cand_priors" in data and "cand_valid" in data:
            self.cand_actions[:n] = data["cand_actions"][src].to(dtype=torch.int32)
            self.cand_qs[:n] = data["cand_qs"][src].to(dtype=torch.float32)
            self.cand_priors[:n] = data["cand_priors"][src].to(dtype=torch.float32)
            self.cand_valid[:n] = data["cand_valid"][src].to(dtype=torch.bool)
        else:
            self.cand_actions[:n].fill_(-1)
            self.cand_qs[:n].zero_()
            self.cand_priors[:n].zero_()
            self.cand_valid[:n].zero_()
        self.priorities[:n] = np.asarray(data["priorities"][src], dtype=np.float64)
        self.size = n
        self.ptr = n % self.capacity
        self.total_added = int(data.get("total_added", n))
        return n
