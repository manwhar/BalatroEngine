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

from .layers import symlog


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
    ) -> None:
        super().__init__()
        self.d = int(d)
        self.n_bins = int(n_bins)
        self.v_min = float(v_min)
        self.v_max = float(v_max)

        self.net = nn.Sequential(
            nn.Linear(self.d, self.d),
            nn.GELU(),
            nn.Linear(self.d, self.n_bins),
        )
        # Uniform edges & centers in symlog space
        edges = torch.linspace(self.v_min, self.v_max, self.n_bins + 1)
        centers = 0.5 * (edges[:-1] + edges[1:])
        bin_width = float((self.v_max - self.v_min) / self.n_bins)
        self.sigma = float(sigma_ratio * bin_width)

        self.register_buffer("edges", edges, persistent=False)
        self.register_buffer("centers", centers, persistent=False)
        self.register_buffer("bin_values", symexp(centers), persistent=False)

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
        """Projects raw scalar targets `(B,)` into HL-Gauss two-hot/Gaussian bin probabilities `(B, n_bins)`."""
        y = symlog(targets.float()).clamp(self.v_min, self.v_max)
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

    def __init__(self, d: int) -> None:
        super().__init__()
        hid = max(64, int(d) // 2)
        self.net = nn.Sequential(
            nn.Linear(int(d), hid),
            nn.GELU(),
            nn.Linear(hid, 3),
        )
        # Start near neutral probabilities / zero dollar prediction on migration
        nn.init.zeros_(self.net[2].weight)
        nn.init.zeros_(self.net[2].bias)

    def forward(self, ro: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        out = self.net(ro).float()
        return out[:, 0], out[:, 1], out[:, 2]

    def loss(
        self,
        preds: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
        ret_win: torch.Tensor,
        ret_ante: torch.Tensor,
        ret_dlr: torch.Tensor,
        dlr_mask: torch.Tensor,
        weights: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        """Computes combined auxiliary loss and scalar logging breakdown."""
        logit_win, logit_ante, pred_dlr = preds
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
            dlr_l1 = (dlr_vec * mask_f).sum() / mask_f.sum().clamp(min=1.0)
        total = win_bce + ante_bce + 0.25 * dlr_l1
        metrics = {
            "aux_win_bce": float(win_bce.detach().item()),
            "aux_ante_bce": float(ante_bce.detach().item()),
            "aux_dlr_l1": float(dlr_l1.detach().item()),
            "p_win_mean": float(torch.sigmoid(logit_win.detach()).mean().item()),
        }
        return total, metrics

