"""PPO optimizer & update loop ported from AnteZero `az_run95`."""

from __future__ import annotations

import math
import torch
import torch.nn as nn

from ..models import speed as SP
from ..models.optim import build_optimizer, muon_params
from .anchor import AnchorPolicy
from .config import RLConfig
from .rollout import RolloutBuffer, explained_variance
from .schedules import compute_lr, update_ent_controller, update_kl_controller, update_share_controller


def new_share_ctl(cfg: RLConfig) -> dict:
    """Initial state for the gradient-share controller."""
    return {
        "vf": float(cfg.vf_coef),
        "ent": float(cfg.ent_coef),
        "ema_pg": None,
        "ema_ent": None,
        "ema_vl": None,
        "n": 0,
    }


class PPOTrainer:
    """Clipped-surrogate PPO with `BatchedMuon + fused Adam`, KL/entropy/share controllers, and OOM fallback."""

    def __init__(self, cfg: RLConfig, net, dev: torch.device, opt=None, *, anchor: AnchorPolicy | None = None) -> None:
        self.cfg = cfg
        self.net = net
        self.model = net.model
        self.dev = dev
        self.anchor: AnchorPolicy | None = anchor
        lr0, _, _ = cfg.resolved_lr()
        if opt is None:
            self.opt, self.emb_ids = build_optimizer(
                net.model,
                optimizer=cfg.optimizer,
                lr=lr0,
                weight_decay=cfg.weight_decay,
                muon_wd=cfg.muon_wd,
                embed_adam=cfg.embed_adam,
                fast_opt=True,
                dev=dev,
                emb_params=net.emb_params,
                shop_preview_lr_mult=float(getattr(cfg, "shop_preview_lr_mult", 1.0)),
            )
        else:
            self.opt, self.emb_ids = opt, set()
        self.shop_pv_ids: set[int] = {
            id(p) for n, p in net.model.named_parameters() if n.startswith("shop_preview.")
        }
        self.pick_train = net.pick_train or net.model.pick_cards
        self.state: dict = {
            "kl_ctl": {"m": 1.0, "ema": None},
            "ent_ctl": {"coef": float(cfg.ent_coef), "ema": None},
        }
        self.share = bool(getattr(cfg, "share_ctl", False))
        self._share_active = True
        self.trunk: list[nn.Parameter] = []
        if self.share:
            self.trunk = muon_params(net.model, embed_adam=cfg.embed_adam, emb_params=net.emb_params)
            self.state["share_ctl"] = new_share_ctl(cfg)
        self.buffer: RolloutBuffer | None = None
        self.buf_dev = dev
        self.pgather = None
        self.amp = False
        self.lr = float("nan")

    def state_dict(self) -> dict:
        return self.state

    def load_state_dict(self, d: dict) -> None:
        use_ent_ctl = (self.cfg.ent_target > 0.0) or (getattr(self.cfg, "ent_target_end", -1.0) >= 0.0)
        ent_ctl = d.get("ent_ctl") if use_ent_ctl else None
        self.state = {
            "kl_ctl": dict(d["kl_ctl"]),
            "ent_ctl": dict(ent_ctl) if ent_ctl else {"coef": float(self.cfg.ent_coef), "ema": None},
        }
        if self.share:
            self.state["share_ctl"] = dict(d.get("share_ctl") or new_share_ctl(self.cfg))

    def setup(self, obs_dim: int, n_actions: int, amp: bool) -> None:
        c = self.cfg
        self.amp = bool(amp)
        self.buf_dev = torch.device(c.buf_device) if c.buf_device else self.dev
        self.pgather = SP.PinnedGather(self.dev) if (c.pinned_gather and self.buf_dev.type == "cpu" and self.dev.type == "cuda") else None
        self.buffer = RolloutBuffer(
            c.num_steps,
            c.num_envs,
            obs_dim,
            n_actions,
            self.dev,
            self.buf_dev,
            track_aux=bool(self.model.aux is not None),
        )

    def begin_update(self, update: int, steps: int) -> float:
        c = self.cfg
        lr = compute_lr(c, update, steps, self.state["kl_ctl"])
        frozen = bool(self.net.emb_params) and (c.embed_freeze_updates < 0 or update < c.embed_freeze_updates)
        sp_mult = float(getattr(c, "shop_preview_lr_mult", 1.0))
        for gp in self.opt.param_groups:
            is_emb = frozen and any(id(p) in self.emb_ids for p in gp["params"])
            is_sp = bool(self.shop_pv_ids) and all(id(p) in self.shop_pv_ids for p in gp["params"])
            if is_emb:
                gp["lr"] = 0.0
            elif is_sp:
                gp["lr"] = lr * sp_mult
            else:
                gp["lr"] = lr * float(gp.get("lr_mult", 1.0))
        self.lr = lr
        return lr

    def update(self, last_x: torch.Tensor, update: int) -> dict[str, float]:
        critic_only = bool(getattr(self.cfg, "critic_warmup_updates", 0) > 0 and update <= self.cfg.critic_warmup_updates)
        anchor_coef = float(self.cfg.anchor_kl_at(update - 1)) if self.anchor is not None else 0.0
        if self.anchor is not None and self.anchor.should_release(self.cfg, update - 1):
            self.anchor = None
            anchor_coef = 0.0
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"[PPO] Released frozen anchor policy at update {update} (schedule complete)", flush=True)

        ent_target_now = float(self.cfg.ent_target_at(update - 1)) if hasattr(self.cfg, "ent_target_at") else float(self.cfg.ent_target)
        if self.share:
            self._share_active = (update >= self.cfg.share_start) and (not critic_only)
            do_share = (not critic_only) and ((update - 1) % max(1, self.cfg.share_every) == 0)
            use_ent_target = (not self.cfg.share_ent_ctl) and (ent_target_now > 0.0)
            if use_ent_target:
                self.state["share_ctl"]["ent"] = float(self.state["ent_ctl"]["coef"])
            pg, vl, ent, kl, ev, gnorm, vf_used, ent_used, aux_m = self._optimize(
                last_x, None, share=do_share, critic_only=critic_only, anchor_coef=anchor_coef
            )
            if not critic_only:
                update_kl_controller(self.cfg, update, kl, self.state["kl_ctl"])
                if use_ent_target:
                    self.state["share_ctl"]["ent"] = update_ent_controller(
                        self.cfg, update, ent, self.state["ent_ctl"]
                    )
            return {
                "pg": pg,
                "vl": vl,
                "ent": ent,
                "kl": kl,
                "explained_var": ev,
                "grad_norm": gnorm,
                "lr": self.lr,
                "kl_factor": float(self.state["kl_ctl"]["m"]),
                "ent_coef": ent_used,
                "ent_target": ent_target_now,
                "vf_coef": vf_used,
                "anchor_kl_coef": anchor_coef if (self.anchor is not None and not critic_only) else 0.0,
                **aux_m,
            }
        ent_coef = float(self.state["ent_ctl"]["coef"])
        pg, vl, ent, kl, ev, gnorm, vf_used, _, aux_m = self._optimize(
            last_x, ent_coef, share=False, critic_only=critic_only, anchor_coef=anchor_coef
        )
        if not critic_only:
            update_kl_controller(self.cfg, update, kl, self.state["kl_ctl"])
            update_ent_controller(self.cfg, update, ent, self.state["ent_ctl"])
        return {
            "pg": pg,
            "vl": vl,
            "ent": ent,
            "kl": kl,
            "explained_var": ev,
            "grad_norm": gnorm,
            "lr": self.lr,
            "kl_factor": float(self.state["kl_ctl"]["m"]),
            "ent_coef": ent_coef,
            "ent_target": ent_target_now,
            "vf_coef": vf_used,
            "anchor_kl_coef": anchor_coef if (self.anchor is not None and not critic_only) else 0.0,
            **aux_m,
        }

    def _optimize(
        self,
        last_x: torch.Tensor,
        ent_coef: float | None,
        *,
        share: bool = False,
        critic_only: bool = False,
        anchor_coef: float = 0.0,
    ) -> tuple[float, float, float, float, float, float, float, float, dict[str, float]]:
        c = self.cfg
        assert self.buffer is not None
        vf_used = float(c.vf_coef)
        ent_used = float(c.ent_coef if ent_coef is None else ent_coef)
        measured_share = False
        ctl = self.state.get("share_ctl")
        last_v, last_aux = self.model.predict_value_and_aux(last_x, amp=self.amp and self.dev.type == "cuda")
        b = self.buffer.gae(last_v.float(), c.gamma, c.gae_lambda, last_aux=last_aux)
        ev = explained_variance(b.values, b.ret)
        n = self.buffer.T * self.buffer.E
        self.model.train()
        stats = []
        gnorms: list[float] = []
        aux_accum: dict[str, list[float]] = {}

        for _ in range(c.epochs):
            perm = torch.randperm(n, device=self.dev)
            for i in range(0, n, c.minibatch_size):
                jb = perm[i : i + c.minibatch_size]
                a_mb = b.adv[jb]
                a_mb = (a_mb - a_mb.mean()) / (a_mb.std() + 1e-8)
                while True:
                    cs = c.microbatch_size or len(jb)
                    try:
                        if self.share and ctl is not None:
                            if share and not stats and not measured_share:
                                self._share_measure(b, jb, a_mb)
                                measured_share = True
                            vf_used, ent_used = float(ctl["vf"]), float(ctl["ent"])
                        acc, mb_aux = self._minibatch(
                            jb, a_mb, b, ent_used, vf_used, critic_only=critic_only, anchor_coef=anchor_coef
                        )
                        break
                    except torch.OutOfMemoryError:
                        if cs <= 1:
                            raise
                    self.opt.zero_grad(set_to_none=True)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    self._handle_oom(cs)
                    b = b._replace(x=self.buffer.x.reshape(n, *self.buffer.x.shape[2:]))
                gn = float(nn.utils.clip_grad_norm_(self.model.parameters(), c.max_grad_norm).item())
                self.opt.step()
                stats.append(acc)
                gnorms.append(gn)
                for ak, av in mb_aux.items():
                    aux_accum.setdefault(ak, []).append(av)

        aux_mean = {k: float(sum(vs) / len(vs)) for k, vs in aux_accum.items() if vs}
        if not stats:
            return float("nan"), float("nan"), float("nan"), float("nan"), ev, 0.0, vf_used, ent_used, aux_mean
        mean_acc = torch.stack(stats).mean(0).cpu().tolist()
        return mean_acc[0], mean_acc[1], mean_acc[2], mean_acc[3], ev, float(sum(gnorms) / len(gnorms)), vf_used, ent_used, aux_mean

    def _handle_oom(self, cs: int) -> None:
        c = self.cfg
        assert self.buffer is not None
        if cs > 512 or self.buf_dev.type == "cpu":
            c.microbatch_size = max(1, cs // 2)
            print(f"[PPO] OOM at microbatch {cs}: retrying with microbatch {c.microbatch_size}", flush=True)
            return
        cpu = torch.device("cpu")
        self.buffer.x = self.buffer.x.to(cpu).pin_memory() if torch.cuda.is_available() else self.buffer.x.to(cpu)
        self.buf_dev = cpu
        if self.pgather is None and c.pinned_gather and self.dev.type == "cuda":
            self.pgather = SP.PinnedGather(self.dev)
        c.buf_device = "cpu"
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[PPO] OOM at microbatch {cs}: moved rollout obs buffer to pinned CPU", flush=True)

    def _forward_losses(
        self, b, j: torch.Tensor, a_: torch.Tensor, nb: int, *, compute_anchor: bool = False
    ):
        if self.buf_dev.type == self.dev.type:
            xb = b.x[j]
        elif self.pgather is not None:
            xb = self.pgather(b.x, j)
        else:
            xb = b.x[j.cpu()].to(self.dev, non_blocking=True)

        want_extras = (self.model.v_dist is not None) or (self.model.aux is not None)
        if want_extras:
            lp, v, ent_sum, v_logits, aux_preds = self.model.evaluate_actions(
                xb,
                b.mask[j],
                b.actions[j],
                b.specs[j],
                b.picks[j],
                b.pick_masks[j],
                amp=self.amp and self.dev.type == "cuda",
                pick_fn=self.pick_train,
                return_extras=True,
            )
        else:
            lp, v, ent_sum = self.model.evaluate_actions(
                xb,
                b.mask[j],
                b.actions[j],
                b.specs[j],
                b.picks[j],
                b.pick_masks[j],
                amp=self.amp and self.dev.type == "cuda",
                pick_fn=self.pick_train,
            )
            v_logits = None
            aux_preds = None

        d = lp - b.logp[j]
        ratio = d.exp()
        pg = torch.max(-a_ * ratio, -a_ * ratio.clamp(1.0 - self.cfg.clip, 1.0 + self.cfg.clip)).sum() / nb
        if self.model.v_dist is not None and v_logits is not None:
            vl = self.model.v_dist.loss(v_logits, b.ret[j]) * (len(j) / float(nb))
        else:
            vl = 0.5 * ((v - b.ret[j]) ** 2).sum() / nb

        aux_loss = None
        aux_m: dict[str, float] = {}
        if self.model.aux is not None and aux_preds is not None and b.ret_win is not None:
            al, aux_m = self.model.aux.loss(aux_preds, b.ret_win[j], b.ret_ante[j], b.ret_dlr[j], b.dlr_mask[j])
            aux_loss = al * (len(j) / float(nb))

        akl_loss = None
        if compute_anchor and self.anchor is not None:
            akl, akl_val = self.anchor.kl_penalty(
                xb,
                b.mask[j],
                b.actions[j],
                b.specs[j],
                b.picks[j],
                b.pick_masks[j],
                lp,
                amp=self.amp and self.dev.type == "cuda",
                pick_fn=self.pick_train,
            )
            akl_loss = akl * (len(j) / float(nb))
            aux_m["anchor_kl"] = akl_val
        return pg, vl, ent_sum / nb, ratio, d, aux_loss, akl_loss, aux_m

    def _share_measure(self, b, jb: torch.Tensor, a_mb: torch.Tensor) -> None:
        c = self.cfg
        ctl = self.state["share_ctl"]
        nb = len(jb)
        cs = c.microbatch_size or nb
        norms: list[float] = []
        for term in range(3):
            self.opt.zero_grad(set_to_none=True)
            for c0 in range(0, nb, cs):
                pg, vl, ent, _, _, _, _, _ = self._forward_losses(b, jb[c0 : c0 + cs], a_mb[c0 : c0 + cs], nb)
                (pg if term == 0 else ent if term == 1 else vl).backward()
            gs = [q.grad.float().norm() for q in self.trunk if q.grad is not None]
            norms.append(float(torch.stack(gs).norm().item()) if gs else 0.0)
        self.opt.zero_grad(set_to_none=True)
        update_share_controller(c, ctl, norms[0], norms[1], norms[2], active=self._share_active)

    def _minibatch(
        self,
        jb: torch.Tensor,
        a_mb: torch.Tensor,
        b,
        ent_coef: float,
        vf_coef: float,
        *,
        critic_only: bool = False,
        anchor_coef: float = 0.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        c = self.cfg
        nb = len(jb)
        cs = c.microbatch_size or nb
        self.opt.zero_grad(set_to_none=True)
        acc = torch.zeros(4, device=self.dev)
        aux_sums: dict[str, float] = {}
        aux_w = 0.0
        aux_coef = float(getattr(c, "aux_coef", 0.25))
        use_anchor = bool((not critic_only) and (self.anchor is not None) and (anchor_coef > 0.0))
        for c0 in range(0, nb, cs):
            j = jb[c0 : c0 + cs]
            pg, vl, ent, ratio, d, aux_loss, akl_loss, aux_m = self._forward_losses(
                b, j, a_mb[c0 : c0 + cs], nb, compute_anchor=use_anchor
            )
            if critic_only:
                loss = vf_coef * vl
            else:
                loss = pg + vf_coef * vl - ent_coef * ent
            if aux_loss is not None and aux_coef > 0.0:
                loss = loss + aux_coef * aux_loss
            if akl_loss is not None and anchor_coef > 0.0:
                loss = loss + anchor_coef * akl_loss
            loss.backward()
            with torch.no_grad():
                kl = ((ratio - 1.0) - d).sum() / nb
                acc += torch.stack([pg.detach(), vl.detach(), ent.detach(), kl])
                if aux_m:
                    w = len(j) / float(nb)
                    aux_w += w
                    for k, v in aux_m.items():
                        aux_sums[k] = aux_sums.get(k, 0.0) + v * w
        if aux_w > 0.0:
            aux_sums = {k: v / aux_w for k, v in aux_sums.items()}
        return acc, aux_sums
