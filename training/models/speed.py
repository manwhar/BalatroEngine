"""Exact-math throughput helpers: length bucketing, pinned transfers, optional compile, BatchedMuon.

Credits: Ported from `namecallfilter/antezero` (`agent/src/antezero_agent/speed.py`).
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import sys
import sysconfig
import time
import warnings

import torch


def bucket_plan(hist: list[int], k: int, rnd: int, cap: int, min_rows: int = 2) -> list[tuple[int, int]]:
    """Optimal dynamic-programming partition of length histogram `hist` into `<= k` padded buckets."""
    vals: list[int] = []
    cnts: list[int] = []
    for ln, c in enumerate(hist):
        if not c:
            continue
        g = min(cap, -(-ln // rnd) * rnd) if ln else min(cap, rnd)
        if vals and vals[-1] == g:
            cnts[-1] += int(c)
        else:
            vals.append(g)
            cnts.append(int(c))
    n = len(vals)
    if n == 0:
        return []
    cum = [0]
    for c in cnts:
        cum.append(cum[-1] + c)
    tot = cum[-1]
    if k <= 1 or n == 1 or tot < 2 * min_rows:
        return [(tot, vals[-1])]

    inf = float("inf")
    best = [[inf] * (n + 1) for _ in range(k + 1)]
    arg = [[-1] * (n + 1) for _ in range(k + 1)]
    best[0][0] = 0.0
    for b in range(1, k + 1):
        for j in range(1, n + 1):
            for i in range(j):
                if best[b - 1][i] == inf or cum[j] - cum[i] < min_rows:
                    continue
                cost = best[b - 1][i] + (cum[j] - cum[i]) * vals[j - 1]
                if cost < best[b][j]:
                    best[b][j] = cost
                    arg[b][j] = i
    nb = min(range(1, k + 1), key=lambda b: (best[b][n], b))
    if best[nb][n] == inf:
        return [(tot, vals[-1])]
    out: list[tuple[int, int]] = []
    j = n
    for b in range(nb, 0, -1):
        i = arg[b][j]
        out.append((cum[j] - cum[i], vals[j - 1]))
        j = i
    return out[::-1]


_STATE: dict[str, str | None] = {"off": None}
SITES: list[CompiledSite] = []
COMPILE_MODE: dict[str, str] = {"mode": "default"}


def toolchain_problem() -> str | None:
    """Returns None if a C compiler + Python.h toolchain looks present, else an explanation."""
    if os.name == "nt":
        # Windows inductor/triton requires MSVC + Triton wheel (often unavailable on Py 3.14).
        try:
            import triton  # type: ignore  # noqa: F401
        except Exception:
            return "Triton is not installed on Windows; eager PyTorch SDPA + bf16 is used instead"
        return None
    inc = sysconfig.get_paths().get("include") or ""
    dirs = [inc] + [
        d
        for v in ("CPATH", "CPLUS_INCLUDE_PATH", "C_INCLUDE_PATH")
        for d in os.environ.get(v, "").split(os.pathsep)
        if d
    ]
    ver = f"{sys.version_info.major}.{sys.version_info.minor}"
    if not any((Path(d) / "Python.h").exists() for d in dirs):
        return f"Python.h not found for Python {ver}"
    cc = os.environ.get("CC") or "cc"
    if not (shutil.which(cc) or shutil.which("gcc") or shutil.which("clang")):
        return f"no C compiler found ({cc}, gcc, clang)"
    return None


def configure_compile() -> None:
    """Applies torch._dynamo / _inductor settings before compilation."""
    import torch._dynamo.config as dc
    import torch._inductor.config as ic

    ic.fallback_random = True
    if hasattr(ic, "shape_padding"):
        # Prevent pad_mm.is_mm_compute_bound from emitting narrow batch-size range guards across len_buckets.
        ic.shape_padding = False
    if hasattr(ic, "assume_32bit_indexing"):
        ic.assume_32bit_indexing = True
    for k_ in ("capture_scalar_outputs",):
        if hasattr(dc, k_):
            setattr(dc, k_, True)
    for k_ in ("recompile_limit", "cache_size_limit"):
        if hasattr(dc, k_):
            setattr(dc, k_, max(64, getattr(dc, k_)))


def _snap() -> tuple[int, int, int]:
    from torch._dynamo.utils import counters

    return (
        counters["frames"]["total"],
        counters["stats"]["unique_graphs"],
        sum(counters["graph_break"].values()),
    )


def disable_compile(reason: str) -> None:
    if _STATE["off"] is None:
        _STATE["off"] = reason
        warnings.warn(
            f"torch.compile failed; falling back to eager mode: {reason}",
            stacklevel=3,
        )


def is_compile_off() -> bool:
    return _STATE["off"] is not None


class CompiledSite:
    """Optional `torch.compile` wrapper that falls back cleanly to eager execution."""

    def __init__(self, name: str, fn, enabled: bool = True) -> None:
        self.name = name
        self.fn = fn
        mode = None if COMPILE_MODE["mode"] == "default" else COMPILE_MODE["mode"]
        self.cfn = torch.compile(fn, dynamic=True, mode=mode) if enabled else None
        self.calls = self.frames = self.graphs = self.breaks = self.recompiles = 0
        self.t_compile = 0.0
        if enabled:
            SITES.append(self)

    def __call__(self, *args, **kwargs):
        if self.cfn is None or is_compile_off():
            return self.fn(*args, **kwargs)
        s0, t0 = _snap(), time.time()
        try:
            out = self.cfn(*args, **kwargs)
        except Exception as ex:  # noqa: BLE001
            line = str(ex).strip().splitlines()[0][:240] if str(ex).strip() else ""
            disable_compile(f"{self.name}: {type(ex).__name__}: {line}")
            return self.fn(*args, **kwargs)
        s1 = _snap()
        df = s1[0] - s0[0]
        if df:
            self.t_compile += time.time() - t0
            if self.calls == 0:
                self.frames += df
            else:
                self.recompiles += df
        self.graphs += s1[1] - s0[1]
        self.breaks += s1[2] - s0[2]
        self.calls += 1
        return out


class PinnedGather:
    """Gathers CPU rollout slices through pinned memory for non-blocking H2D transfer."""

    def __init__(self, dev: torch.device) -> None:
        self.dev = dev
        self.buf: torch.Tensor | None = None
        self.ev: torch.cuda.Event | None = None

    def __call__(self, src: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
        jc = idx.cpu()
        n = len(jc)
        if (
            self.buf is None
            or self.buf.shape[0] < n
            or self.buf.shape[1:] != src.shape[1:]
            or self.buf.dtype != src.dtype
        ):
            if self.ev is not None:
                self.ev.synchronize()
            self.buf = torch.empty((n, *src.shape[1:]), dtype=src.dtype, pin_memory=True)
        elif self.ev is not None:
            self.ev.synchronize()
        out = self.buf[:n]
        torch.index_select(src, 0, jc, out=out)
        xb = out.to(self.dev, non_blocking=True)
        self.ev = torch.cuda.Event()
        self.ev.record()
        return xb


class BatchedMuon(torch.optim.Muon):
    """PyTorch Muon optimizer batching Newton-Schulz orthogonalization across same-shape matrices."""

    @torch.no_grad()
    def step(self, closure=None):
        from torch.optim._muon import _adjust_lr

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            params, grads, bufs = [], [], []
            self._init_group(group, params, grads, bufs)
            if not params:
                continue
            lr, wd, mom = float(group["lr"]), group["weight_decay"], group["momentum"]
            a, b, c = group["ns_coefficients"]
            torch._foreach_lerp_(bufs, grads, 1 - mom)
            ups = torch._foreach_lerp(grads, bufs, mom) if group["nesterov"] else bufs
            by_shape: dict[tuple[int, ...], list[int]] = {}
            for i, p in enumerate(params):
                by_shape.setdefault(tuple(p.shape), []).append(i)
            for shape, idx in by_shape.items():
                G = torch.stack([ups[i] for i in idx]).bfloat16()
                tr = shape[0] > shape[1]
                if tr:
                    G = G.transpose(1, 2)
                G = G / G.norm(dim=(1, 2), keepdim=True).clamp(min=group["eps"])
                for _ in range(group["ns_steps"]):
                    gram = torch.bmm(G, G.transpose(1, 2))
                    upd = torch.baddbmm(gram, gram, gram, beta=b, alpha=c)
                    G = torch.baddbmm(G, upd, G, beta=a)
                if tr:
                    G = G.transpose(1, 2)
                ps = [params[i] for i in idx]
                if wd:
                    torch._foreach_mul_(ps, 1 - lr * wd)
                torch._foreach_add_(
                    ps,
                    list(G.to(ps[0].dtype).unbind(0)),
                    alpha=-_adjust_lr(lr, group["adjust_lr_fn"], torch.Size(shape)),
                )
        return loss
