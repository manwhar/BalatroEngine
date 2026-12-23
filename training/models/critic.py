"""Distributional critic (`HLGaussValueHead`) and unbiased auxiliary heads (`AuxiliaryHeads`).

Separated from `policy.py` to keep value-distribution math, symlog transforms, and
long-horizon auxiliary supervision (`P(win)`, `P(beat_ante)`, `dollars`) modular and
independently testable.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .layers import ZeroLinear, symlog


def symexp(x: torch.Tensor) -> torch.Tensor:
    """Inverse of `symlog`: `sign(x) * (exp(|x|) - 1)`, clamped safely against float32 overflow."""
    return torch.sign(x) * torch.expm1(torch.abs(x).clamp(max=20.0))


class HLGaussValueHead(nn.Module):
    """Categorical HL-Gauss distributional value head in symlog space (Farebrother et al., 2024).

    Operating over `symlog` bins (`[-1.0, 4.5]` -> raw returns `[-1.72, +89.0]`) gives fine
    precision across `[0, 1]` (pure `P(win)` mode), `[0, 30]` (Ante-8 blind rewards), and
    `[30, 50]` (Ante-16 endless runs) without MSE gradient explosions.
    """

    def __init__(
        self,
        d: int,
        *,
        n_bins: int = 64,
        v_min: float = -1.0,
        v_max: float = 4.5,
        sigma_ratio: float = 0.75,
        use_symlog: bool = True,
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.n_bins = int(n_bins)
        self.v_min = float(v_min)
        self.v_max = float(v_max)
        self.use_symlog = bool(use_symlog)

        self.net = nn.Sequential(
            nn.Linear(self.d, self.d),
            nn.GELU(),
            nn.Linear(self.d, self.n_bins),
        )
        edges = torch.linspace(self.v_min, self.v_max, self.n_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        bin_width = float((self.v_max - self.v_min) / self.n_bins)
        self.sigma = float(sigma_ratio * bin_width)

        self.register_buffer("edges", edges, persistent=False)
        self.register_buffer("centers", centers, persistent=False)
        bin_values = symexp(centers) if self.use_symlog else centers.clone()
        self.register_buffer("bin_values", bin_values, persistent=False)

    def forward_logits(self, ro: torch.Tensor) -> torch.Tensor:
        """Maps readout embedding `(B, d)` -> bin logits `(B, n_bins)`."""
        return self.net(ro)

    def expected_value(self, logits: torch.Tensor) -> torch.Tensor:
        """Computes scalar expected value `E[symexp(Z)]` `(B,)` in float32."""
        probs = F.softmax(logits.float(), dim=-1)
        return (probs * self.bin_values.to(device=logits.device, dtype=torch.float32)).sum(dim=-1)

    def forward(self, ro: torch.Tensor) -> torch.Tensor:
        """Returns scalar value estimate `(B,)` matching legacy scalar critic output shape."""
        return self.expected_value(self.forward_logits(ro))

    def target_probs(self, targets: torch.Tensor) -> torch.Tensor:
        """Projects raw scalar targets `(B,)` into HL-Gauss bin probabilities `(B, n_bins)`."""
        t_f = symlog(targets.float()) if self.use_symlog else targets.float()
        y = t_f.clamp(self.v_min, self.v_max)
        edges = self.edges.to(device=y.device, dtype=torch.float32)
        denom = math.sqrt(2.0) * self.sigma
        cdf = 0.5 * (1.0 + torch.erf((edges[None, :] - y[:, None]) / denom))
        probs = (cdf[:, 1:] - cdf[:, :-1]).clamp(min=0.0)
        z = probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        return probs / z

    def loss_per_sample(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """Per-sample HL-Gauss cross-entropy `(B,)` against binned distribution of `targets`."""
        with torch.no_grad():
            tgt = self.target_probs(targets)
        log_p = F.log_softmax(logits.float(), dim=-1)
        return -(tgt * log_p).sum(dim=-1)

    def loss(self, logits: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor | None = None) -> torch.Tensor:
        """Cross-entropy between HL-Gauss target distribution and predicted bin logits."""
        vec = self.loss_per_sample(logits, targets)
        if weights is not None:
            w = weights.float()
            return (vec * w).sum() / w.sum().clamp(min=1e-6)
        return vec.mean()


class AuxiliaryHeads(nn.Module):
    """Multi-horizon auxiliary prediction heads on transformer readout `ro (B, d)`.

    Outputs `(logit_win_run, logit_beat_ante, pred_dollars_sym)`:
    - `logit_win_run`: calibrated `P(win Ante 8)` across all 15 decks and 8 stakes.
    - `logit_beat_ante`: dense `P(beat current Ante's Boss)`.
    - `pred_dollars_sym`: short-horizon `symlog(future_dollars)` economy forecast.
    """

    def __init__(self, d: int, *, n_ante_survival: int = 0) -> None:
        super().__init__()
        hid = max(64, int(d) // 2)
        self.n_ante_survival = int(n_ante_survival)
        self.net = nn.Sequential(
            nn.Linear(int(d), hid),
            nn.GELU(),
            nn.Linear(hid, 3),
        )
        # Start near neutral probabilities / zero dollar prediction on migration
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)
        self.ante_surv: nn.Linear | None = (
            nn.Linear(hid, self.n_ante_survival) if self.n_ante_survival > 0 else None
        )
        if self.ante_surv is not None:
            nn.init.zeros_(self.ante_surv.weight)
            nn.init.zeros_(self.ante_surv.bias)

    def forward(self, ro: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.net(ro).float()
        return out[:, 0], out[:, 1], out[:, 2]

    def forward_all(
        self, ro: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Returns `(logit_win_run, logit_beat_ante, pred_dollars_sym, logit_ante_surv | None)`."""
        h = self.net[1](self.net[0](ro))
        out = self.net[2](h).float()
        surv = self.ante_surv(h).float() if self.ante_surv is not None else None
        return out[:, 0], out[:, 1], out[:, 2], surv

    def loss(
        self,
        preds: tuple[torch.Tensor, ...],
        ret_win: torch.Tensor,
        ret_ante: torch.Tensor,
        ret_dlr: torch.Tensor,
        dlr_mask: torch.Tensor,
        weights: torch.Tensor | None = None,
        *,
        ret_surv: torch.Tensor | None = None,
        cur_ante: torch.Tensor | None = None,
        dlr_denom: float | None = None,
        surv_denom: float | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Computes combined auxiliary loss and scalar logging breakdown."""
        logit_win, logit_ante, pred_dlr = preds[0], preds[1], preds[2]
        surv_logits = preds[3] if len(preds) > 3 else None
        win_vec = F.binary_cross_entropy_with_logits(logit_win, ret_win.float().clamp(0.0, 1.0), reduction="none")
        ante_vec = F.binary_cross_entropy_with_logits(logit_ante, ret_ante.float().clamp(0.0, 1.0), reduction="none")
        dlr_vec = F.smooth_l1_loss(pred_dlr, ret_dlr.float(), reduction="none")

        mask_f = dlr_mask.float()
        if weights is not None:
            w = weights.float()
            w_denom = w.sum().clamp(min=1e-6)
            win_bce = (win_vec * w).sum() / w_denom
            ante_bce = (ante_vec * w).sum() / w_denom
            dlr_w = mask_f * w
            dlr_l1 = (dlr_vec * dlr_w).sum() / dlr_w.sum().clamp(min=1e-6)
        else:
            win_bce = win_vec.mean()
            ante_bce = ante_vec.mean()
            if dlr_denom is not None:
                dlr_l1 = (dlr_vec * mask_f).sum() / max(1e-6, float(dlr_denom))
            else:
                dlr_l1 = (dlr_vec * mask_f).sum() / mask_f.sum().clamp(min=1.0)
        total = win_bce + ante_bce + 0.25 * dlr_l1
        metrics = {
            "aux_win_bce": float(win_bce.detach().item()),
            "aux_ante_bce": float(ante_bce.detach().item()),
            "aux_dlr_l1": float(dlr_l1.detach().item()),
            "p_win_mean": float(torch.sigmoid(logit_win.detach()).mean().item()),
        }
        if surv_logits is not None and ret_surv is not None and cur_ante is not None:
            n_s = surv_logits.shape[1]
            targets_idx = torch.arange(1, n_s + 1, device=surv_logits.device, dtype=torch.long)[None, :]
            active = (targets_idx >= cur_ante[:, None].long()).float()
            if weights is not None:
                active = active * weights.float()[:, None]
            surv_vec = F.binary_cross_entropy_with_logits(
                surv_logits.float(), ret_surv.float().clamp(0.0, 1.0), reduction="none"
            )
            if weights is None and surv_denom is not None:
                surv_bce = (surv_vec * active).sum() / max(1e-6, float(surv_denom))
            else:
                surv_bce = (surv_vec * active).sum() / active.sum().clamp(min=1.0)
            total = total + 0.30 * surv_bce
            metrics["aux_surv_bce"] = float(surv_bce.detach().item())
        return total, metrics


def make_hl_gauss_head(d: int, critic_type: str = "hl_gauss_pwin") -> HLGaussValueHead:
    """Builds the canonical `HLGaussValueHead` matching `critic_type`."""
    if critic_type == "hl_gauss_pwin":
        return HLGaussValueHead(
            d, n_bins=51, v_min=-0.06, v_max=1.06, sigma_ratio=0.75, use_symlog=False
        )
    return HLGaussValueHead(d)


class _FoldCritic(nn.Module):
    """Lightweight cross-attention readout on mid-trunk tokens + distributional head for one fold."""

    def __init__(self, d: int, heads: int, critic_type: str = "hl_gauss_pwin") -> None:
        super().__init__()
        self.d = int(d)
        self.h = int(heads)
        self.dh = self.d // self.h
        self.q = nn.Parameter(torch.randn(1, self.d) * 0.02)
        self.norm_kv = nn.LayerNorm(self.d)
        self.k_proj = nn.Linear(self.d, self.d)
        self.v_proj = nn.Linear(self.d, self.d)
        self.out_proj = ZeroLinear(self.d, self.d)
        self.head = make_hl_gauss_head(self.d, critic_type=critic_type)

    def forward_logits(
        self, h_mid: torch.Tensor, pad: torch.Tensor, ro_base: torch.Tensor
    ) -> torch.Tensor:
        """Pools mid-trunk entity tokens `(B, L, d)` into residual `ro_e` and returns bin logits."""
        bsz, seq_len, d = h_mid.shape
        kv = self.norm_kv(h_mid)
        k = self.k_proj(kv).view(bsz, seq_len, self.h, self.dh).transpose(1, 2)
        v = self.v_proj(kv).view(bsz, seq_len, self.h, self.dh).transpose(1, 2)
        q = self.q.view(1, 1, self.h, self.dh).expand(bsz, 1, self.h, self.dh).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=~pad[:, None, None, :])
        ro_delta = self.out_proj(attn.transpose(1, 2).reshape(bsz, d))
        return self.head.forward_logits(ro_base.detach() + ro_delta)


class CrossFittedCriticEnsemble(nn.Module):
    """E-fold cross-fitted critic heads branched off mid-trunk layer `max(0, L - 2)`.

    Each fold `e` is trained strictly out-of-fold (`seed_fold != e`) so search leaf evaluations
    along seed `s` (fold `s % E`) never Goodhart an in-sample overfitted critic.
    """

    def __init__(
        self,
        d: int,
        heads: int,
        *,
        n_folds: int = 4,
        critic_type: str = "hl_gauss_pwin",
    ) -> None:
        super().__init__()
        self.n_folds = max(2, int(n_folds))
        self.critic_type = str(critic_type)
        self.folds = nn.ModuleList(
            [_FoldCritic(d, heads, critic_type=self.critic_type) for _ in range(self.n_folds)]
        )

    def forward_logits(
        self, h_mid: torch.Tensor, pad: torch.Tensor, ro_base: torch.Tensor
    ) -> torch.Tensor:
        """Returns `(B, E, n_bins)` categorical critic logits across all folds."""
        return torch.stack(
            [f.forward_logits(h_mid, pad, ro_base) for f in self.folds], dim=1
        )

    def values_from_logits(self, fold_logits: torch.Tensor) -> torch.Tensor:
        """Converts `(B, E, n_bins)` logits into expected scalar values `(B, E)`."""
        probs = F.softmax(fold_logits.float(), dim=-1)
        bv = self.folds[0].head.bin_values.to(device=fold_logits.device, dtype=torch.float32)
        return (probs * bv[None, None, :]).sum(dim=-1)

    def aggregate_oof(
        self,
        fold_values: torch.Tensor,
        seed_folds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Averages fold values strictly out-of-fold when `seed_folds` (`0..E-1`) is provided."""
        if seed_folds is None:
            return fold_values.mean(dim=1)
        e_idx = torch.arange(self.n_folds, device=fold_values.device, dtype=seed_folds.dtype)
        oof = (seed_folds[:, None] % self.n_folds) != e_idx[None, :]
        oof = torch.where(seed_folds[:, None] < 0, torch.ones_like(oof), oof)
        oof_f = oof.float()
        return (fold_values * oof_f).sum(dim=1) / oof_f.sum(dim=1).clamp(min=1.0)

    def aggregate_lcb(
        self,
        fold_values: torch.Tensor,
        seed_folds: torch.Tensor | None = None,
        *,
        lcb_beta: float = 0.5,
    ) -> torch.Tensor:
        """Computes `(mean - lcb_beta * std)` in float32 across active OOF (or all) fold critics."""
        vf = fold_values.float()
        if seed_folds is not None and self.n_folds >= 3:
            e_idx = torch.arange(self.n_folds, device=vf.device, dtype=seed_folds.dtype)
            oof = (seed_folds[:, None] % self.n_folds) != e_idx[None, :]
            oof = torch.where(seed_folds[:, None] < 0, torch.ones_like(oof), oof)
            w = oof.float()
            cnt = w.sum(dim=1, keepdim=True).clamp(min=1.0)
            mu = (vf * w).sum(dim=1, keepdim=True) / cnt
            var = (((vf - mu) ** 2) * w).sum(dim=1, keepdim=True) / cnt
            std = var.clamp(min=0.0).sqrt().squeeze(1)
            mu_s = mu.squeeze(1)
        else:
            mu_s = vf.mean(dim=1)
            std = vf.std(dim=1, unbiased=False) if self.n_folds >= 2 else torch.zeros_like(mu_s)
        beta = float(lcb_beta)
        return (mu_s - beta * std) if beta != 0.0 else mu_s

    def loss(
        self,
        fold_logits: torch.Tensor,
        targets: torch.Tensor,
        seed_folds: torch.Tensor,
        weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, float]:
        """Strict out-of-fold HL-Gauss cross-entropy (`grad == 0` when `seed_fold == e`).

        Weights each active `(sample, fold)` pair by `1 / n_active_folds` so shared trunk gradient
        magnitude matches a single un-replicated value head. Returns `(loss, mean_oof_brier)`.
        """
        tgt_probs = self.folds[0].head.target_probs(targets.float())  # (B, n_bins)
        log_p = F.log_softmax(fold_logits.float(), dim=-1)  # (B, E, n_bins)
        ce_be = -(tgt_probs[:, None, :] * log_p).sum(dim=-1)  # (B, E)

        e_idx = torch.arange(self.n_folds, device=fold_logits.device, dtype=seed_folds.dtype)
        oof = (seed_folds[:, None] % self.n_folds) != e_idx[None, :]
        oof = torch.where(seed_folds[:, None] < 0, torch.ones_like(oof), oof)
        oof_f = oof.float()
        per_sample_ce = (ce_be * oof_f).sum(dim=1) / oof_f.sum(dim=1).clamp(min=1.0)

        if weights is not None:
            w = weights.float()
            loss_t = (per_sample_ce * w).sum() / w.sum().clamp(min=1e-6)
        else:
            loss_t = per_sample_ce.mean()

        with torch.no_grad():
            v_oof = self.aggregate_oof(self.values_from_logits(fold_logits), seed_folds).clamp(0.0, 1.0)
            oof_brier = float(((v_oof - targets.float()) ** 2).mean().item())
        return loss_t, oof_brier


DETACHED_CTX_GROUPS: tuple[str, ...] = (
    "scalars",
    "counts",
    "macro_ctx",
    "tactical_ctx",
    "shop_cap_ctx",
    "shop_econ_ctx",
    "run_history_ctx",
)


def extract_ctx_slices(groups: list[tuple[str, int, int, int]]) -> list[tuple[str, int, int]]:
    """Returns `(name, start, length)` slices for `DETACHED_CTX_GROUPS` from `obs_layout()`."""
    by_name = {str(g[0]): (int(g[1]), int(g[2]) * int(g[3])) for g in groups}
    return [(k, by_name[k][0], by_name[k][1]) for k in DETACHED_CTX_GROUPS if k in by_name]


class DetachedEnsembleCritic(nn.Module):
    """Standalone E-fold LayerNorm+SiLU HL-Gauss critic operating on `ro.detach()` + raw macro scalars.

    Eliminates the in-sample `ro_base` leak in `CrossFittedCriticEnsemble` and gives explicit
    access to uncompressed economy, deck-stat, blind, and run-history context vectors.
    """

    def __init__(
        self,
        d_ro: int,
        ctx_slices: list[tuple[str, int, int]],
        *,
        n_folds: int = 5,
        hidden: int = 256,
        dropout: float = 0.10,
        critic_type: str = "hl_gauss_pwin",
    ) -> None:
        super().__init__()
        self.d_ro = int(d_ro)
        self.ctx_slices = [(str(n), int(s), int(w)) for n, s, w in ctx_slices]
        self.d_ctx = sum(w for _, _, w in self.ctx_slices)
        self.n_folds = max(2, int(n_folds))
        self.hidden = int(hidden)
        self.dropout = float(dropout)
        self.critic_type = str(critic_type)
        d_in = self.d_ro + self.d_ctx
        self.ro_norm = nn.LayerNorm(self.d_ro)
        self.ctx_norm = nn.LayerNorm(self.d_ctx) if self.d_ctx > 0 else nn.Identity()

        proto_head = make_hl_gauss_head(self.hidden, critic_type=self.critic_type)
        self.n_bins = int(proto_head.n_bins)
        self.v_min = float(proto_head.v_min)
        self.v_max = float(proto_head.v_max)
        self.sigma = float(proto_head.sigma)
        self.register_buffer("edges", proto_head.edges.clone(), persistent=False)
        self.register_buffer("centers", proto_head.centers.clone(), persistent=False)
        self.register_buffer("bin_values", proto_head.bin_values.clone(), persistent=False)

        self.folds = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(d_in, self.hidden),
                    nn.LayerNorm(self.hidden),
                    nn.SiLU(),
                    nn.Dropout(self.dropout),
                    nn.Linear(self.hidden, self.hidden),
                    nn.LayerNorm(self.hidden),
                    nn.SiLU(),
                    nn.Dropout(self.dropout),
                    nn.Linear(self.hidden, self.n_bins),
                )
                for _ in range(self.n_folds)
            ]
        )

    def extract_ctx(self, obs_t: torch.Tensor) -> torch.Tensor:
        if self.d_ctx == 0:
            return obs_t.new_zeros((obs_t.shape[0], 0), dtype=torch.float32)
        parts = [obs_t[:, s : s + w].float() for _, s, w in self.ctx_slices]
        return symlog(torch.cat(parts, dim=-1).clamp(-1e6, 1e6))

    def _build_features(self, ro: torch.Tensor, obs_t: torch.Tensor | None = None, ctx: torch.Tensor | None = None) -> torch.Tensor:
        r_f = self.ro_norm(ro.detach().float())
        if self.d_ctx == 0:
            return r_f
        if ctx is None:
            assert obs_t is not None, "Either obs_t or pre-extracted ctx must be provided."
            ctx = self.extract_ctx(obs_t)
        return torch.cat([r_f, self.ctx_norm(ctx.float())], dim=-1)

    def forward_fold_logits(
        self, ro: torch.Tensor, obs_t: torch.Tensor | None = None, ctx: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Returns `(B, E, n_bins)` logits across all independent ensemble folds."""
        feat = self._build_features(ro, obs_t=obs_t, ctx=ctx)
        return torch.stack([head(feat) for head in self.folds], dim=1)

    def values_from_logits(self, fold_logits: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(fold_logits.float(), dim=-1)
        bv = self.bin_values.to(device=fold_logits.device, dtype=torch.float32)
        return (probs * bv[None, None, :]).sum(dim=-1)

    def target_probs(self, targets: torch.Tensor) -> torch.Tensor:
        y = targets.float().clamp(self.v_min, self.v_max)
        edges = self.edges.to(device=y.device, dtype=torch.float32)
        denom = math.sqrt(2.0) * self.sigma
        cdf = 0.5 * (1.0 + torch.erf((edges[None, :] - y[:, None]) / denom))
        probs = (cdf[:, 1:] - cdf[:, :-1]).clamp(min=0.0)
        return probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    def _oof_mask(self, bsz: int, device: torch.device, seed_folds: torch.Tensor | None) -> torch.Tensor:
        if seed_folds is None or self.n_folds < 2:
            return torch.ones((bsz, self.n_folds), device=device, dtype=torch.float32)
        e_idx = torch.arange(self.n_folds, device=device, dtype=seed_folds.dtype)
        oof = (seed_folds[:, None] % self.n_folds) != e_idx[None, :]
        oof = torch.where(seed_folds[:, None] < 0, torch.ones_like(oof), oof)
        return oof.float()

    @torch.no_grad()
    def predict_oof(
        self,
        ro: torch.Tensor,
        obs_t: torch.Tensor | None = None,
        *,
        ctx: torch.Tensor | None = None,
        seed_folds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        vals = self.values_from_logits(self.forward_fold_logits(ro, obs_t=obs_t, ctx=ctx))
        w = self._oof_mask(vals.shape[0], vals.device, seed_folds)
        return (vals * w).sum(dim=1) / w.sum(dim=1).clamp(min=1.0)

    @torch.no_grad()
    def predict_lcb(
        self,
        ro: torch.Tensor,
        obs_t: torch.Tensor | None = None,
        *,
        ctx: torch.Tensor | None = None,
        seed_folds: torch.Tensor | None = None,
        lcb_beta: float = 0.5,
    ) -> torch.Tensor:
        vals = self.values_from_logits(self.forward_fold_logits(ro, obs_t=obs_t, ctx=ctx)).float()
        w = self._oof_mask(vals.shape[0], vals.device, seed_folds)
        cnt = w.sum(dim=1, keepdim=True).clamp(min=1.0)
        mu = (vals * w).sum(dim=1, keepdim=True) / cnt
        var = (((vals - mu) ** 2) * w).sum(dim=1, keepdim=True) / cnt
        mu_s = mu.squeeze(1)
        std = var.clamp(min=0.0).sqrt().squeeze(1)
        beta = float(lcb_beta)
        return (mu_s - beta * std).clamp(0.0, 1.0) if beta != 0.0 else mu_s.clamp(0.0, 1.0)

    def loss_hl_gauss(
        self,
        fold_logits: torch.Tensor,
        targets: torch.Tensor,
        seed_folds: torch.Tensor,
        weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, float]:
        tgt_probs = self.target_probs(targets.float())
        log_p = F.log_softmax(fold_logits.float(), dim=-1)
        ce_be = -(tgt_probs[:, None, :] * log_p).sum(dim=-1)
        oof_f = self._oof_mask(fold_logits.shape[0], fold_logits.device, seed_folds)
        per_sample = (ce_be * oof_f).sum(dim=1) / oof_f.sum(dim=1).clamp(min=1.0)
        if weights is not None:
            w = weights.float()
            loss_t = (per_sample * w).sum() / w.sum().clamp(min=1e-6)
        else:
            loss_t = per_sample.mean()
        with torch.no_grad():
            vals = self.values_from_logits(fold_logits)
            v_oof = ((vals * oof_f).sum(dim=1) / oof_f.sum(dim=1).clamp(min=1.0)).clamp(0.0, 1.0)
            oof_brier = float(((v_oof - targets.float()) ** 2).mean().item())
        return loss_t, oof_brier


def save_detached_critic(path: str | Path, critic: DetachedEnsembleCritic, meta: dict | None = None) -> None:
    from pathlib import Path as _Path

    p = _Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "kind": "detached_ensemble_critic",
            "config": {
                "d_ro": critic.d_ro,
                "ctx_slices": critic.ctx_slices,
                "n_folds": critic.n_folds,
                "hidden": critic.hidden,
                "dropout": critic.dropout,
                "critic_type": critic.critic_type,
            },
            "state_dict": critic.state_dict(),
            "meta": dict(meta or {}),
        },
        p,
    )


def load_detached_critic(path: str | Path, device: torch.device | str = "cpu") -> DetachedEnsembleCritic:
    ck = torch.load(path, map_location=device, weights_only=False)
    cfg = ck["config"]
    critic = DetachedEnsembleCritic(
        d_ro=int(cfg["d_ro"]),
        ctx_slices=list(cfg["ctx_slices"]),
        n_folds=int(cfg["n_folds"]),
        hidden=int(cfg["hidden"]),
        dropout=float(cfg.get("dropout", 0.10)),
        critic_type=str(cfg.get("critic_type", "hl_gauss_pwin")),
    ).to(device)
    critic.load_state_dict(ck["state_dict"])
    critic.eval()
    critic.requires_grad_(False)
    return critic



