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

    def __init__(
        self,
        cfg: RLConfig,
        net,
        dev: torch.device,
        opt=None,
        *,
        anchor: AnchorPolicy | None = None,
        bu_anchor: AnchorPolicy | None = None,
    ) -> None:
        self.cfg = cfg
        self.net = net
        self.model = net.model
        self.dev = dev
        self.anchor: AnchorPolicy | None = anchor
        self.bu_anchor: AnchorPolicy | None = bu_anchor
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
            id(p) for n, p in net.model.named_parameters() if n.startswith(("shop_preview.", "shop_econ."))
        }
        self.pick_train = net.pick_train or net.model.pick_cards
        opts = getattr(self.opt, "opts", None)
        if opts is not None and len(opts) >= 2:
            self._muon_params = [p for g in opts[0].param_groups for p in g["params"] if p.requires_grad]
            self._adam_params = [p for o in opts[1:] for g in o.param_groups for p in g["params"] if p.requires_grad]
        else:
            self._muon_params = []
            self._adam_params = [p for g in self.opt.param_groups for p in g["params"] if p.requires_grad]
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
        self.pgather = SP.PinnedGather(self.dev) if (c.pinned_gather and self.dev.type == "cuda") else None
        if getattr(c, "crn_mode", False):
            self.buffer = None
        else:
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
        critic_only = bool(getattr(c, "critic_warmup_updates", 0) > 0 and (update + 1) <= c.critic_warmup_updates)
        cw_lr = float(getattr(c, "critic_warmup_lr", 0.0))
        if critic_only and cw_lr > 0.0:
            lr = cw_lr
        else:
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
        assert self.buffer is not None
        last_v, last_aux = self.model.predict_value_and_aux(last_x, amp=self.amp and self.dev.type == "cuda")
        b = self.buffer.gae(last_v.float(), self.cfg.gamma, self.cfg.gae_lambda, last_aux=last_aux)
        return self.update_from_batch(b, update)

    def update_from_batch(self, b, update: int) -> dict[str, float]:
        critic_only = bool(getattr(self.cfg, "critic_warmup_updates", 0) > 0 and update <= self.cfg.critic_warmup_updates)
        saved_req: list[tuple[torch.nn.Parameter, bool]] | None = None
        if critic_only and getattr(self.model, "critic_folds", None) is not None:
            saved_req = []
            for pname, param in self.model.named_parameters():
                is_cr = pname.startswith(("v_dist.", "v.", "critic_folds.", "aux."))
                saved_req.append((param, bool(param.requires_grad)))
                if not is_cr:
                    param.requires_grad_(False)
        anchor_coef = float(self.cfg.anchor_kl_at(update - 1)) if self.anchor is not None else 0.0
        if self.anchor is not None and self.anchor.should_release(self.cfg, update - 1):
            self.anchor = None
            anchor_coef = 0.0
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"[PPO] Released frozen anchor policy at update {update} (schedule complete)", flush=True)
        bu_kl_coef = float(self.cfg.bu_kl_at(update - 1)) if (self.bu_anchor is not None and hasattr(self.cfg, "bu_kl_at")) else 0.0
        if self.bu_anchor is not None and AnchorPolicy.should_release_bu(self.cfg, update - 1):
            self.bu_anchor = None
            bu_kl_coef = 0.0
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print(f"[PPO] Released BU macro KL teacher at update {update} (schedule complete)", flush=True)

        ent_target_now = float(self.cfg.ent_target_at(update - 1)) if hasattr(self.cfg, "ent_target_at") else float(self.cfg.ent_target)
        if self.share:
            self._share_active = (update >= self.cfg.share_start) and (not critic_only)
            do_share = (not critic_only) and ((update - 1) % max(1, self.cfg.share_every) == 0)
            use_ent_target = (not self.cfg.share_ent_ctl) and (ent_target_now > 0.0)
            if use_ent_target:
                self.state["share_ctl"]["ent"] = float(self.state["ent_ctl"]["coef"])
            try:
                pg, vl, ent, kl, ev, gnorm, gnorm_m, gnorm_a, vf_used, ent_used, aux_m = self._optimize_batch(
                    b, None, share=do_share, critic_only=critic_only, anchor_coef=anchor_coef, bu_kl_coef=bu_kl_coef
                )
            finally:
                if saved_req is not None:
                    for param, req in saved_req:
                        param.requires_grad_(req)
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
                "grad_norm_muon": gnorm_m,
                "grad_norm_adam": gnorm_a,
                "lr": self.lr,
                "kl_factor": float(self.state["kl_ctl"]["m"]),
                "ent_coef": ent_used,
                "ent_target": ent_target_now,
                "vf_coef": vf_used,
                "anchor_kl_coef": anchor_coef if (self.anchor is not None and not critic_only) else 0.0,
                "bu_kl_coef": bu_kl_coef if (self.bu_anchor is not None and not critic_only) else 0.0,
                **aux_m,
            }
        ent_coef = float(self.state["ent_ctl"]["coef"])
        try:
            pg, vl, ent, kl, ev, gnorm, gnorm_m, gnorm_a, vf_used, _, aux_m = self._optimize_batch(
                b, ent_coef, share=False, critic_only=critic_only, anchor_coef=anchor_coef, bu_kl_coef=bu_kl_coef
            )
        finally:
            if saved_req is not None:
                for param, req in saved_req:
                    param.requires_grad_(req)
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
            "grad_norm_muon": gnorm_m,
            "grad_norm_adam": gnorm_a,
            "lr": self.lr,
            "kl_factor": float(self.state["kl_ctl"]["m"]),
            "ent_coef": ent_coef,
            "ent_target": ent_target_now,
            "vf_coef": vf_used,
            "anchor_kl_coef": anchor_coef if (self.anchor is not None and not critic_only) else 0.0,
            "bu_kl_coef": bu_kl_coef if (self.bu_anchor is not None and not critic_only) else 0.0,
            **aux_m,
        }

    def _clip_gradients(self) -> tuple[float, float, float]:
        """Clips Muon trunk and Adam head/embed groups separately so Muon norms do not crush Adam steps."""
        c = self.cfg
        muon_clip = float(getattr(c, "muon_max_grad_norm", 0.0) or c.max_grad_norm)
        adam_clip = float(getattr(c, "adam_max_grad_norm", 0.0) or c.max_grad_norm)
        muon_active = [p for p in self._muon_params if p.grad is not None]
        adam_active = [p for p in self._adam_params if p.grad is not None]
        gn_m = float(nn.utils.clip_grad_norm_(muon_active, muon_clip).item()) if muon_active else 0.0
        gn_a = float(nn.utils.clip_grad_norm_(adam_active, adam_clip).item()) if adam_active else 0.0
        return math.hypot(gn_m, gn_a), gn_m, gn_a

    def _iter_minibatches(self, b, n: int, mb_size: int):
        """Yields minibatch index tensors, keeping all K siblings of a CRN group together when present."""
        gid = getattr(b, "group_id", None)
        if gid is None:
            perm = torch.randperm(n, device=self.dev)
            for i in range(0, n, mb_size):
                yield perm[i : i + mb_size]
            return
        order = torch.argsort(gid, stable=True)
        _, counts = torch.unique_consecutive(gid[order], return_counts=True)
        grp_slices = list(torch.split(order, counts.tolist()))
        perm_g = torch.randperm(len(grp_slices)).tolist()
        cur: list[torch.Tensor] = []
        cur_len = 0
        for gi in perm_g:
            sl = grp_slices[gi]
            if cur and cur_len + len(sl) > mb_size:
                yield torch.cat(cur, dim=0)
                cur = []
                cur_len = 0
            cur.append(sl)
            cur_len += len(sl)
        if cur:
            yield torch.cat(cur, dim=0)

    def _optimize_batch(
        self,
        b,
        ent_coef: float | None,
        *,
        share: bool = False,
        critic_only: bool = False,
        anchor_coef: float = 0.0,
        bu_kl_coef: float = 0.0,
    ) -> tuple[float, float, float, float, float, float, float, float, float, float, dict[str, float]]:
        c = self.cfg
        vf_used = float(c.vf_coef)
        ent_used = float(c.ent_coef if ent_coef is None else ent_coef)
        measured_share = False
        ctl = self.state.get("share_ctl")
        ev = explained_variance(b.values, b.ret)
        n = int(b.actions.shape[0])
        use_dr_grpo = bool(getattr(b, "group_id", None) is not None and getattr(c, "dr_grpo", True))
        adv_scale = max(0.05, float(getattr(c, "dr_grpo_adv_scale", 0.35)))
        self.model.train()
        stats = []
        gnorms: list[float] = []
        gnorms_m: list[float] = []
        gnorms_a: list[float] = []
        aux_accum: dict[str, list[float]] = {}

        for _ in range(c.epochs):
            for jb in self._iter_minibatches(b, n, c.minibatch_size):
                a_mb = b.adv[jb]
                am_full = getattr(b, "actor_mask", None)
                if use_dr_grpo:
                    a_mb = a_mb / adv_scale
                elif am_full is not None and bool(am_full[jb].any().item()):
                    a_act = a_mb[am_full[jb].bool()]
                    a_mb = (a_mb - a_act.mean()) / (a_act.std() + 1e-8)
                else:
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
                            jb,
                            a_mb,
                            b,
                            ent_used,
                            vf_used,
                            critic_only=critic_only,
                            anchor_coef=anchor_coef,
                            bu_kl_coef=bu_kl_coef,
                        )
                        break
                    except torch.OutOfMemoryError:
                        if cs <= 1:
                            raise
                    self.opt.zero_grad(set_to_none=True)
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    self._handle_oom(cs, b)
                    if self.buffer is not None and b.x.shape[0] == self.buffer.T * self.buffer.E:
                        b = b._replace(x=self.buffer.x.reshape(n, *self.buffer.x.shape[2:]))
                gn, gn_m, gn_a = self._clip_gradients()
                self.opt.step()
                stats.append(acc)
                gnorms.append(gn)
                gnorms_m.append(gn_m)
                gnorms_a.append(gn_a)
                for ak, av in mb_aux.items():
                    aux_accum.setdefault(ak, []).append(av)

        aux_mean = {k: float(sum(vs) / len(vs)) for k, vs in aux_accum.items() if vs}
        if not stats:
            return float("nan"), float("nan"), float("nan"), float("nan"), ev, 0.0, 0.0, 0.0, vf_used, ent_used, aux_mean
        mean_acc = torch.stack(stats).mean(0).cpu().tolist()
        k_n = float(len(gnorms))
        return (
            mean_acc[0],
            mean_acc[1],
            mean_acc[2],
            mean_acc[3],
            ev,
            float(sum(gnorms) / k_n),
            float(sum(gnorms_m) / k_n),
            float(sum(gnorms_a) / k_n),
            vf_used,
            ent_used,
            aux_mean,
        )

    def _handle_oom(self, cs: int, b=None) -> None:
        c = self.cfg
        if cs > 512 or self.buf_dev.type == "cpu":
            c.microbatch_size = max(1, cs // 2)
            print(f"[PPO] OOM at microbatch {cs}: retrying with microbatch {c.microbatch_size}", flush=True)
            return
        cpu = torch.device("cpu")
        if self.buffer is not None:
            self.buffer.x = self.buffer.x.to(cpu).pin_memory() if torch.cuda.is_available() else self.buffer.x.to(cpu)
        elif b is not None and b.x.device.type != "cpu":
            b.x.data = b.x.to(cpu).pin_memory() if torch.cuda.is_available() else b.x.to(cpu)
        self.buf_dev = cpu
        if self.pgather is None and c.pinned_gather and self.dev.type == "cuda":
            self.pgather = SP.PinnedGather(self.dev)
        c.buf_device = "cpu"
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(f"[PPO] OOM at microbatch {cs}: moved rollout obs buffer to pinned CPU", flush=True)

    def _value_loss_chunk(self, v: torch.Tensor, v_logits: torch.Tensor | None, b, j: torch.Tensor, nb: int) -> torch.Tensor:
        w_mc = max(0.0, min(1.0, float(getattr(self.cfg, "v_mc_blend", 0.0)))) if hasattr(self.cfg, "v_mc_blend") else 0.0
        has_mc = w_mc > 0.0 and getattr(b, "ret_win", None) is not None
        scale = len(j) / float(nb)
        if self.model.v_dist is not None and v_logits is not None:
            vl_td = self.model.v_dist.loss(v_logits, b.ret[j])
            if has_mc:
                vl_mc = self.model.v_dist.loss(v_logits, b.ret_win[j])
                vl_raw = (1.0 - w_mc) * vl_td + w_mc * vl_mc
            else:
                vl_raw = vl_td
            return vl_raw * scale
        vl_td = 0.5 * ((v - b.ret[j]) ** 2).mean()
        if has_mc:
            vl_mc = 0.5 * ((v - b.ret_win[j]) ** 2).mean()
            vl_raw = (1.0 - w_mc) * vl_td + w_mc * vl_mc
        else:
            vl_raw = vl_td
        return vl_raw * scale

    def _forward_losses(
        self,
        b,
        j: torch.Tensor,
        a_: torch.Tensor,
        nb: int,
        *,
        nb_actor: int | None = None,
        anchor_coef: float = 0.0,
        bu_kl_coef: float = 0.0,
        critic_only: bool = False,
        dlr_denom: float | None = None,
        surv_denom: float | None = None,
    ):
        if b.x.device.type == self.dev.type:
            xb = b.x[j]
        elif self.pgather is not None:
            xb = self.pgather(b.x, j)
        else:
            xb = b.x[j.cpu()].to(self.dev, non_blocking=True)

        use_amp = self.amp and self.dev.type == "cuda"
        ret_surv_j = b.ret_surv[j] if getattr(b, "ret_surv", None) is not None else None
        am_full = getattr(b, "actor_mask", None)
        am_j = am_full[j].bool() if am_full is not None else None
        n_act = max(1.0, float(nb_actor if nb_actor is not None else nb))

        if critic_only:
            has_folds = getattr(self.model, "critic_folds", None) is not None
            if has_folds:
                with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                    out = self.model(xb, extra=True, return_folds=True)
                ro = out[3][:, 0].detach()
                fold_logits = out[6]
                with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                    if self.model.v_dist is not None:
                        v_logits = self.model.v_dist.forward_logits(ro)
                        v = self.model.v_dist.expected_value(v_logits)
                    else:
                        assert self.model.v is not None
                        v_logits = None
                        v = self.model.v(ro).squeeze(-1).float()
                    aux_preds = self.model.aux.forward_all(ro) if self.model.aux is not None else None
            else:
                # Freeze trunk/actor during critic_warmup_updates by running trunk under no_grad and detaching readout `ro`
                with torch.no_grad(), torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                    out = self.model(xb, extra=True)
                ro = out[3][:, 0].detach()
                fold_logits = None
                with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                    if self.model.v_dist is not None:
                        v_logits = self.model.v_dist.forward_logits(ro)
                        v = self.model.v_dist.expected_value(v_logits)
                    else:
                        assert self.model.v is not None
                        v_logits = None
                        v = self.model.v(ro).squeeze(-1).float()
                    aux_preds = self.model.aux.forward_all(ro) if self.model.aux is not None else None
            vl = self._value_loss_chunk(v, v_logits, b, j, nb)
            aux_loss = None
            aux_m: dict[str, float] = {}
            if fold_logits is not None and b.ret_win is not None:
                sf_b = getattr(b, "seed_folds", None)
                sf_j = sf_b[j] if sf_b is not None else torch.full((len(j),), -1, device=self.dev, dtype=torch.long)
                vl_f, oof_brier = self.model.critic_folds.loss(fold_logits, b.ret_win[j].clamp(0.0, 1.0), sf_j)
                vl = 0.5 * (vl + vl_f * (len(j) / float(nb)))
                aux_m["oof_brier"] = oof_brier
            if self.model.aux is not None and aux_preds is not None and b.ret_win is not None:
                al, aux_m_sub = self.model.aux.loss(
                    aux_preds,
                    b.ret_win[j],
                    b.ret_ante[j],
                    b.ret_dlr[j],
                    b.dlr_mask[j],
                    ret_surv=ret_surv_j,
                    cur_ante=b.ante[j],
                    dlr_denom=dlr_denom,
                    surv_denom=surv_denom,
                )
                aux_m.update(aux_m_sub)
                aux_loss = al * (len(j) / float(nb))
            z = torch.zeros((), device=self.dev)
            ones = torch.ones_like(b.ret[j])
            zeros = torch.zeros_like(b.ret[j])
            return z, vl, z, ones, zeros, aux_loss, None, aux_m

        want_extras = (self.model.v_dist is not None) or (self.model.aux is not None)
        use_folds = want_extras and (getattr(self.model, "critic_folds", None) is not None)
        if want_extras:
            eval_out = self.model.evaluate_actions(
                xb,
                b.mask[j],
                b.actions[j],
                b.specs[j],
                b.picks[j],
                b.pick_masks[j],
                amp=use_amp,
                pick_fn=self.pick_train,
                return_extras=True,
                ent_mask=am_j,
                return_fold_logits=use_folds,
            )
            lp, v, ent_sum, v_logits, aux_preds = eval_out[:5]
            fold_logits = eval_out[5] if len(eval_out) > 5 else None
        else:
            lp, v, ent_sum = self.model.evaluate_actions(
                xb,
                b.mask[j],
                b.actions[j],
                b.specs[j],
                b.picks[j],
                b.pick_masks[j],
                amp=use_amp,
                pick_fn=self.pick_train,
                ent_mask=am_j,
            )
            v_logits = None
            aux_preds = None
            fold_logits = None

        raw_d = (lp - b.logp[j]).clamp(-8.0, 8.0)
        d = torch.where(am_j, raw_d, torch.zeros_like(raw_d)) if am_j is not None else raw_d
        ratio = d.exp()
        clip_hi = float(getattr(self.cfg, "clip_high", 0.0) or 0.0) or float(self.cfg.clip)
        pg_std = torch.max(-a_ * ratio, -a_ * ratio.clamp(1.0 - self.cfg.clip, 1.0 + clip_hi))
        # Dual-clip PPO (Ye et al., 2020) prevents unclipped ratio explosions on negative advantages
        pg_vec = torch.where(a_ < 0.0, torch.minimum(pg_std, -a_ * 3.0), pg_std)
        if getattr(b, "behav_logp", None) is not None:
            pg_is = (b.logp[j] - b.behav_logp[j]).clamp(-8.0, 0.5).exp()
            pg_vec = pg_vec * pg_is
        if am_j is not None:
            pg_vec = pg_vec * am_j.float()
        pg = pg_vec.sum() / n_act
        vl = self._value_loss_chunk(v, v_logits, b, j, nb)

        aux_loss = None
        aux_m: dict[str, float] = {}
        if fold_logits is not None and b.ret_win is not None:
            sf_b = getattr(b, "seed_folds", None)
            sf_j = sf_b[j] if sf_b is not None else torch.full((len(j),), -1, device=self.dev, dtype=torch.long)
            vl_f, oof_brier = self.model.critic_folds.loss(fold_logits, b.ret_win[j].clamp(0.0, 1.0), sf_j)
            vl = 0.5 * (vl + vl_f * (len(j) / float(nb)))
            aux_m["oof_brier"] = oof_brier
        if self.model.aux is not None and aux_preds is not None and b.ret_win is not None:
            al, aux_m = self.model.aux.loss(
                aux_preds,
                b.ret_win[j],
                b.ret_ante[j],
                b.ret_dlr[j],
                b.dlr_mask[j],
                ret_surv=ret_surv_j,
                cur_ante=b.ante[j],
                dlr_denom=dlr_denom,
                surv_denom=surv_denom,
            )
            aux_loss = al * (len(j) / float(nb))

        akl_loss = None
        if anchor_coef > 0.0 and self.anchor is not None:
            akl, akl_val = self.anchor.kl_penalty(
                xb,
                b.mask[j],
                b.actions[j],
                b.specs[j],
                b.picks[j],
                b.pick_masks[j],
                lp,
                amp=use_amp,
                pick_fn=None,
                row_mask=am_j,
            )
            akl_loss = akl * (float(anchor_coef) * len(j) / float(nb))
            aux_m["anchor_kl"] = akl_val
        if bu_kl_coef > 0.0 and self.bu_anchor is not None:
            with torch.autocast("cuda", torch.bfloat16, enabled=use_amp):
                c_out = self.model(xb, extra=True)
                c_lp_all, _ = self.model.action_dist(c_out[0], c_out[3], b.mask[j])
            bu_kl, bu_kl_val = self.bu_anchor.macro_action_kl(
                xb, b.mask[j], c_lp_all, amp=use_amp, row_mask=am_j
            )
            bu_term = bu_kl * (float(bu_kl_coef) * len(j) / float(nb))
            akl_loss = bu_term if akl_loss is None else (akl_loss + bu_term)
            aux_m["bu_macro_kl"] = bu_kl_val
        return pg, vl, ent_sum / n_act, ratio, d, aux_loss, akl_loss, aux_m

    def _share_measure(self, b, jb: torch.Tensor, a_mb: torch.Tensor) -> None:
        c = self.cfg
        ctl = self.state["share_ctl"]
        nb = len(jb)
        am_full = getattr(b, "actor_mask", None)
        nb_actor = max(1, int(am_full[jb].sum().item())) if am_full is not None else nb
        cs = c.microbatch_size or nb
        if nb > cs and b.x.device.type == self.dev.type:
            # Pillar 5: exact length-sorted microbatching slashes padding FLOPs & peak VRAM with identical gradients
            with torch.no_grad():
                ord_jb = torch.argsort(self.model.row_lens(b.x[jb]))
                jb = jb[ord_jb]
                a_mb = a_mb[ord_jb]
        norms: list[float] = []
        for term in range(3):
            self.opt.zero_grad(set_to_none=True)
            for c0 in range(0, nb, cs):
                pg, vl, ent, _, _, _, _, _ = self._forward_losses(
                    b, jb[c0 : c0 + cs], a_mb[c0 : c0 + cs], nb, nb_actor=nb_actor
                )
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
        bu_kl_coef: float = 0.0,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        c = self.cfg
        nb = len(jb)
        am_full = getattr(b, "actor_mask", None)
        nb_actor = max(1, int(am_full[jb].sum().item())) if am_full is not None else nb
        cs = c.microbatch_size or nb
        if nb > cs and b.x.device.type == self.dev.type:
            # Pillar 5: exact length-sorted microbatching slashes padding FLOPs & peak VRAM with identical gradients
            with torch.no_grad():
                ord_jb = torch.argsort(self.model.row_lens(b.x[jb]))
                jb = jb[ord_jb]
                a_mb = a_mb[ord_jb]
        dlr_denom_mb: float | None = None
        surv_denom_mb: float | None = None
        if self.model.aux is not None and b.ret_win is not None and nb > cs:
            with torch.no_grad():
                dlr_denom_mb = float(b.dlr_mask[jb].float().sum().item())
                n_s = int(self.model.aux.n_ante_survival)
                if n_s > 0 and getattr(b, "ret_surv", None) is not None:
                    t_idx = torch.arange(1, n_s + 1, device=self.dev, dtype=torch.long)[None, :]
                    surv_denom_mb = float((t_idx >= b.ante[jb][:, None].long()).float().sum().item())
        self.opt.zero_grad(set_to_none=True)
        acc = torch.zeros(4, device=self.dev)
        aux_sums: dict[str, float] = {}
        aux_w = 0.0
        aux_coef = float(getattr(c, "aux_coef", 0.25))
        a_eff = float(anchor_coef) if ((not critic_only) and (self.anchor is not None)) else 0.0
        b_eff = float(bu_kl_coef) if ((not critic_only) and (self.bu_anchor is not None)) else 0.0
        for c0 in range(0, nb, cs):
            j = jb[c0 : c0 + cs]
            chunk_frac = len(j) / float(nb)
            pg, vl, ent, ratio, d, aux_loss, akl_loss, aux_m = self._forward_losses(
                b,
                j,
                a_mb[c0 : c0 + cs],
                nb,
                nb_actor=nb_actor,
                anchor_coef=a_eff,
                bu_kl_coef=b_eff,
                critic_only=critic_only,
                dlr_denom=(dlr_denom_mb * chunk_frac) if dlr_denom_mb is not None else None,
                surv_denom=(surv_denom_mb * chunk_frac) if surv_denom_mb is not None else None,
            )
            if critic_only:
                loss = vf_coef * vl
            else:
                loss = pg + vf_coef * vl - ent_coef * ent
            if aux_loss is not None and aux_coef > 0.0:
                loss = loss + aux_coef * aux_loss
            if akl_loss is not None:
                loss = loss + akl_loss
            loss.backward()
            with torch.no_grad():
                kl = ((ratio - 1.0) - d).clamp(min=0.0, max=0.5).sum() / float(nb_actor)
                acc += torch.stack([pg.detach(), vl.detach(), ent.detach(), kl])
                if aux_m:
                    w = len(j) / float(nb)
                    aux_w += w
                    for k, v in aux_m.items():
                        aux_sums[k] = aux_sums.get(k, 0.0) + v * w
        if aux_w > 0.0:
            aux_sums = {k: v / aux_w for k, v in aux_sums.items()}
        return acc, aux_sums
